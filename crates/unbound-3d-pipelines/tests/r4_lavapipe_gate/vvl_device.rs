use ash::vk;
use unbound_3d_render::error::RenderError;
use unbound_3d_render::render_graph::ResolvedCanvas;
use unbound_3d_render::vk_helpers::{
    DeviceContext, GpuBuffer, GpuImage, ImageBarrierDesc, cmd_transition_image,
};
use unbound_3d_render::vvl_test_support::{VvlHarnessConfig, VvlLavapipeHarness};

pub struct ValidatedLavapipeDevice {
    harness: VvlLavapipeHarness,
    pub ctx: DeviceContext,
}

impl ValidatedLavapipeDevice {
    #[track_caller]
    pub fn try_new() -> Option<Self> {
        let harness =
            VvlLavapipeHarness::try_new(VvlHarnessConfig::new("unbound-3d-r4-lavapipe-gate"))?;
        let ctx = harness.device_context().clone();
        Some(Self { harness, ctx })
    }

    pub fn device_name(&self) -> &str {
        self.harness.device_name()
    }

    pub const fn validation_enabled(&self) -> bool {
        self.harness.validation_enabled()
    }

    pub const fn sync_validation_enabled(&self) -> bool {
        self.harness.sync_validation_enabled()
    }

    pub fn submit_one_time<F>(&self, record: F) -> Result<(), RenderError>
    where
        F: FnOnce(vk::CommandBuffer) -> Result<(), RenderError>,
    {
        self.harness.submit_one_time(record)
    }

    #[track_caller]
    pub fn assert_zero_vvl_errors(&self, context: &str) {
        self.harness.assert_zero_vvl_errors(context);
    }

    pub fn readback_rgba8(
        &self,
        image: &GpuImage,
        old_layout: vk::ImageLayout,
    ) -> Result<Vec<u8>, RenderError> {
        let byte_len = (image.width as usize) * (image.height as usize) * 4;
        let mut buf = GpuBuffer::new(
            &self.ctx,
            byte_len as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let dst_buf = buf.buffer;
        let img = image.image;
        let w = image.width;
        let h = image.height;

        self.submit_one_time(|cmd| {
            cmd_transition_image(
                &self.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: img,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
                    src_access: vk::AccessFlags2::MEMORY_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COPY,
                    dst_access: vk::AccessFlags2::TRANSFER_READ,
                    old_layout,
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
            // SAFETY: Command buffer, source image, and readback buffer are valid.
            unsafe {
                self.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst_buf,
                    std::slice::from_ref(&region),
                );
            }
            cmd_transition_image(
                &self.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: img,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::COPY,
                    src_access: vk::AccessFlags2::TRANSFER_READ,
                    dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
                    dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                    old_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    new_layout: old_layout,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );
            Ok(())
        })?;

        let bytes = buf.read_bytes(&self.ctx.device, byte_len)?;
        buf.destroy(&self.ctx.device);
        Ok(bytes)
    }

    #[track_caller]
    pub fn destroy_device_and_assert_clean(self) -> (usize, usize) {
        self.harness.destroy_device_and_assert_clean()
    }
}

pub fn as_resolved_rgba8(img: &GpuImage) -> ResolvedCanvas {
    ResolvedCanvas {
        image: img.image,
        view: img.view,
        sampled_view: img.view,
        format: vk::Format::R8G8B8A8_UNORM,
        extent: (img.width, img.height, 1),
        mip_levels: img.mip_levels,
        array_layers: img.array_layers,
        aspect: vk::ImageAspectFlags::COLOR,
    }
}
