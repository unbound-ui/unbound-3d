//! 无头 PBR 离屏回归渲染器（[`HeadlessPbrRenderer`]），严格基于 `unbound-3d-render`
//! 公开的 [`HeadlessDevice`] 与 [`PbrRenderer`] 构建，供 Lavapipe 像素回归测试使用。

use ash::vk;
use unbound_3d_core::{FrameVertexUpdate, Mat3x4, MeshData};
use unbound_3d_render::vk_helpers::{
    DeviceContext, GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image,
};
use unbound_3d_render::{
    BindlessPoolStats, BindlessReclaimStats, HeadlessDevice, MeshId, RenderDiagnosticsSnapshot,
    RenderError, RenderResult, SceneInstance, TextureRgba8,
};

use crate::hdri::HdriImage;
use crate::ibl_bake::IblRuntime;
use crate::renderer::{PbrRenderer, RenderPassInput};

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

/// 独立无头 Vulkan 1.3 离屏 PBR 渲染器（构建于 [`HeadlessDevice`] 公开底座之上）。
pub struct HeadlessPbrRenderer {
    device: HeadlessDevice,
    renderer: PbrRenderer,
    offscreen: Option<OffscreenTarget>,
}

/// 兼容别名：指向 [`HeadlessPbrRenderer`]。
pub type HeadlessRenderer = HeadlessPbrRenderer;

impl HeadlessPbrRenderer {
    /// 创建独立无头 Vulkan 1.3 设备与官方 PBR 渲染器。
    ///
    /// 当环境变量 `UNBOUND_TEST_GPU=cpu` 时优先选择 CPU 光栅化设备（如 Mesa Lavapipe）。
    pub fn new() -> RenderResult<Self> {
        let device = HeadlessDevice::new()?;
        let renderer =
            PbrRenderer::new(device.device_context().clone(), vk::Format::R8G8B8A8_UNORM)?;
        Ok(Self {
            device,
            renderer,
            offscreen: None,
        })
    }

    /// 返回当前选中的 Vulkan 物理设备名称。
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.device.device_name()
    }

    /// 返回已启用 Vulkan 1.3 与 Bindless 能力集的设备上下文只读引用。
    #[must_use]
    pub const fn device_context(&self) -> &DeviceContext {
        self.device.device_context()
    }

    /// 返回无头设备的一次性提交命令池句柄。
    #[must_use]
    pub const fn command_pool(&self) -> vk::CommandPool {
        self.device.command_pool()
    }

    /// 在无头设备上同步录制并提交单次命令缓冲（等待队列完成后返回）。
    pub fn submit_one_time<F>(&self, record: F) -> RenderResult<()>
    where
        F: FnOnce(vk::CommandBuffer) -> RenderResult<()>,
    {
        self.device.submit_one_time(record)
    }

    /// 返回内部 [`PbrRenderer`] 只读引用。
    #[must_use]
    pub const fn renderer(&self) -> &PbrRenderer {
        &self.renderer
    }

    /// 返回内部 [`PbrRenderer`] 可变引用。
    #[must_use]
    pub const fn renderer_mut(&mut self) -> &mut PbrRenderer {
        &mut self.renderer
    }

    /// 返回内部 GPU Compute IBL 运行时只读引用。
    #[must_use]
    pub const fn ibl_runtime(&self) -> &IblRuntime {
        self.renderer.ibl_runtime()
    }

    /// 返回全局 Bindless 资源池统计信息。
    #[must_use]
    pub fn bindless_pool_stats(&self) -> BindlessPoolStats {
        self.renderer.bindless_pool_stats()
    }

    /// 解码 `.hdr` / `.exr` 字节流、执行 GPU Compute IBL 烘焙并立即切换环境光。
    pub fn load_hdri_bytes(&mut self, bytes: &[u8]) -> RenderResult<HdriImage> {
        self.renderer.load_hdri_bytes(bytes)
    }

    /// 从线性 [`HdriImage`] 执行 GPU Compute IBL 烘焙并立即切换环境光。
    pub fn load_hdri_image(&mut self, hdri: &HdriImage) -> RenderResult<()> {
        self.renderer.load_hdri_image(hdri)
    }

    /// 从线性 [`HdriImage`] 烘焙新环境光并装入双槽位过渡槽 B（`pending`）。
    pub fn stage_pending_hdri_image(
        &mut self,
        hdri: &HdriImage,
        initial_blend: f32,
    ) -> RenderResult<()> {
        self.renderer.stage_pending_hdri_image(hdri, initial_blend)
    }

    /// 更新双槽位环境光平滑过渡权重（`0.0..=1.0`）。
    pub fn set_ibl_blend(&mut self, blend: f32) -> RenderResult<()> {
        self.renderer.set_ibl_blend(blend)
    }

    /// 晋升双槽位过渡槽 B 为主环境槽 A，并将旧环境排入 `FrameGeneration` 延迟销毁。
    pub fn commit_pending_ibl(&mut self) -> RenderResult<()> {
        self.renderer.commit_pending_ibl()
    }

    /// 推进 Bindless 帧世代并立即回收已完成的延迟销毁资源。
    pub fn reclaim_bindless(&mut self) -> RenderResult<BindlessReclaimStats> {
        self.renderer.reclaim_bindless()
    }

    /// 返回最近一帧的纯数据渲染诊断快照。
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

    /// 设置本帧起生效的多物体场景实例列表。
    pub fn set_instances(&mut self, instances: &[SceneInstance]) {
        self.renderer.set_instances(instances);
    }

    /// 清空多物体场景实例列表。
    pub fn clear_instances(&mut self) {
        self.renderer.clear_instances();
    }

    /// 设置本帧全局 SSBO 48B [`Mat3x4`] 骨骼矩阵池内容。
    pub fn set_skin_matrices(&mut self, matrices: &[Mat3x4]) {
        self.renderer.set_skin_matrices(matrices);
    }

    /// 清空全局骨骼矩阵池。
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

        let ctx = self.device.device_context().clone();
        let needs_rebuild = match &self.offscreen {
            Some(t) => t.image.width != w || t.image.height != h,
            None => true,
        };
        if needs_rebuild {
            let new_target = OffscreenTarget::create(&ctx, w, h)?;
            if let Some(mut old) = self.offscreen.replace(new_target) {
                old.destroy(&ctx.device);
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

        let renderer = &mut self.renderer;
        self.device.submit_one_time(|cmd| {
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
            .read_bytes(&ctx.device, byte_len)
    }

    /// 执行前向 PBR 主通道并直接回读未 Tonemap 的线性 HDR 像素（`R16G16B16A16_SFLOAT` 解码为 `[f32; 4]`），
    /// 供白炉能量守恒测试直接校验精确线性辐射度与零 NaN / Inf。
    pub fn render_hdr_linear_f32(
        &mut self,
        input: &RenderPassInput,
    ) -> RenderResult<Vec<[f32; 4]>> {
        let w = input.target_width;
        let h = input.target_height;
        if w == 0 || h == 0 {
            return Err(RenderError::InvalidInput(
                "offscreen target dimensions must be non-zero".to_owned(),
            ));
        }
        let ctx = self.device.device_context().clone();
        let renderer = &mut self.renderer;
        self.device
            .submit_one_time(|cmd| renderer.pre_render(cmd, input))?;

        let (hdr_image, hdr_w, hdr_h) =
            self.renderer.hdr_resolved_color_image().ok_or_else(|| {
                RenderError::InvalidInput(
                    "hdr resolved target unavailable after pre_render".to_owned(),
                )
            })?;
        let byte_len = (hdr_w as usize)
            .checked_mul(hdr_h as usize)
            .and_then(|px| px.checked_mul(8))
            .ok_or_else(|| {
                RenderError::InvalidInput("hdr linear readback byte length overflow".to_owned())
            })?;
        let mut readback = GpuBuffer::new(
            &ctx,
            byte_len as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let readback_buf = readback.buffer;

        self.device.submit_one_time(|cmd| {
            cmd_transition_image(
                &ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: hdr_image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    src_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                    dst_stage: vk::PipelineStageFlags2::COPY,
                    dst_access: vk::AccessFlags2::TRANSFER_READ,
                    old_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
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
                    width: hdr_w,
                    height: hdr_h,
                    depth: 1,
                });
            unsafe {
                ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    hdr_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    readback_buf,
                    std::slice::from_ref(&region),
                );
            }
            cmd_transition_image(
                &ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: hdr_image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::COPY,
                    src_access: vk::AccessFlags2::TRANSFER_READ,
                    dst_stage: vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                    old_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );
            Ok(())
        })?;

        let raw = readback.read_bytes(&ctx.device, byte_len)?;
        readback.destroy(&ctx.device);

        let mut pixels = Vec::with_capacity((hdr_w as usize) * (hdr_h as usize));
        for chunk in raw.as_chunks::<8>().0 {
            let r = f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            let g = f16_bits_to_f32(u16::from_le_bytes([chunk[2], chunk[3]]));
            let b = f16_bits_to_f32(u16::from_le_bytes([chunk[4], chunk[5]]));
            let a = f16_bits_to_f32(u16::from_le_bytes([chunk[6], chunk[7]]));
            pixels.push([r, g, b, a]);
        }
        Ok(pixels)
    }
}

/// IEEE 754 binary16（`R16G16B16A16_SFLOAT`）按位解码为 `f32`（保留 NaN / Inf 以供白炉零异常校验）。
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // 次正规数归一化。
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        // Inf 或 NaN。
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

impl Drop for HeadlessPbrRenderer {
    fn drop(&mut self) {
        let device = &self.device.device_context().device;
        unsafe {
            let _ = device.device_wait_idle();
        }
        if let Some(mut offscreen) = self.offscreen.take() {
            offscreen.destroy(device);
        }
        self.renderer.destroy();
    }
}
