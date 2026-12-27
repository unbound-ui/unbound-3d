use std::collections::BTreeMap;

use ash::vk;
use unbound_3d_core::{TextureSlot, WrapMode};

use crate::error::{RenderError, RenderResult};
use crate::frame_ring::{StagingAllocation, StagingRingAllocator};
use crate::helpers::generate_default_matcap_rgba8;
use crate::vk_helpers::{
    DeviceContext, GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image,
    submit_one_time,
};

#[derive(Debug, Clone)]
pub struct TextureRgba8 {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl TextureRgba8 {
    pub fn new(width: u32, height: u32, pixels: Vec<u8>) -> RenderResult<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| RenderError::InvalidInput("texture dimensions overflow".to_owned()))?;
        if width == 0 || height == 0 || pixels.len() != expected {
            return Err(RenderError::InvalidInput(format!(
                "invalid RGBA8 texture: {}x{} expected {} bytes, got {}",
                width,
                height,
                expected,
                pixels.len()
            )));
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }
}

pub struct TextureStore {
    textures: BTreeMap<u32, GpuImage>,
    fallback_white: GpuImage,
    fallback_normal: GpuImage,
    fallback_matcap: GpuImage,
    samplers: [[vk::Sampler; 3]; 3],
}

impl TextureStore {
    pub fn create(ctx: &DeviceContext, command_pool: vk::CommandPool) -> RenderResult<Self> {
        Self::create_with_submit(ctx, &mut |record| {
            submit_one_time(ctx, command_pool, |cmd| {
                record(cmd);
                Ok(())
            })
        })
    }

    pub fn create_with_submit<F>(ctx: &DeviceContext, submit: &mut F) -> RenderResult<Self>
    where
        F: FnMut(&mut dyn FnMut(vk::CommandBuffer)) -> RenderResult<()>,
    {
        let white_tex = TextureRgba8::new(1, 1, vec![255, 255, 255, 255])?;
        let normal_tex = TextureRgba8::new(1, 1, vec![128, 128, 255, 255])?;
        let matcap_tex = generate_default_matcap_rgba8(64)?;

        let fallback_white = upload_rgba8_image_with_submit(ctx, submit, &white_tex)?;
        let fallback_normal = upload_rgba8_image_with_submit(ctx, submit, &normal_tex)?;
        let fallback_matcap = upload_rgba8_image_with_submit(ctx, submit, &matcap_tex)?;

        let modes = [
            vk::SamplerAddressMode::CLAMP_TO_EDGE,
            vk::SamplerAddressMode::REPEAT,
            vk::SamplerAddressMode::MIRRORED_REPEAT,
        ];
        let mut samplers = [[vk::Sampler::null(); 3]; 3];
        for (u_idx, &mode_u) in modes.iter().enumerate() {
            for (v_idx, &mode_v) in modes.iter().enumerate() {
                let info = vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(mode_u)
                    .address_mode_v(mode_v)
                    .address_mode_w(vk::SamplerAddressMode::REPEAT);
                samplers[u_idx][v_idx] = unsafe { ctx.device.create_sampler(&info, None)? };
            }
        }

        Ok(Self {
            textures: BTreeMap::new(),
            fallback_white,
            fallback_normal,
            fallback_matcap,
            samplers,
        })
    }

    pub fn upload_rgba8(
        &mut self,
        ctx: &DeviceContext,
        command_pool: vk::CommandPool,
        texture_id: u32,
        tex: &TextureRgba8,
    ) -> RenderResult<()> {
        self.upload_rgba8_with_submit(
            ctx,
            &mut |record| {
                submit_one_time(ctx, command_pool, |cmd| {
                    record(cmd);
                    Ok(())
                })
            },
            texture_id,
            tex,
        )
    }

    pub fn upload_rgba8_with_submit<F>(
        &mut self,
        ctx: &DeviceContext,
        submit: &mut F,
        texture_id: u32,
        tex: &TextureRgba8,
    ) -> RenderResult<()>
    where
        F: FnMut(&mut dyn FnMut(vk::CommandBuffer)) -> RenderResult<()>,
    {
        let gpu_img = upload_rgba8_image_with_submit(ctx, submit, tex)?;
        if let Some(mut old) = self.textures.insert(texture_id, gpu_img) {
            old.destroy(&ctx.device);
        }
        Ok(())
    }

    pub fn upload_rgba8_on_cmd(
        &mut self,
        ctx: &DeviceContext,
        cmd: vk::CommandBuffer,
        texture_id: u32,
        tex: &TextureRgba8,
    ) -> RenderResult<(GpuBuffer, Option<GpuImage>)> {
        let (gpu_img, staging) = create_and_record_rgba8_upload(ctx, cmd, tex)?;
        let old = self.textures.insert(texture_id, gpu_img);
        Ok((staging, old))
    }

    pub fn upload_rgba8_with_staging_ring(
        &mut self,
        ctx: &DeviceContext,
        cmd: vk::CommandBuffer,
        staging_ring: &mut StagingRingAllocator,
        timeline_value: u64,
        texture_id: u32,
        tex: &TextureRgba8,
    ) -> RenderResult<(StagingAllocation, Option<GpuImage>)> {
        let allocation =
            staging_ring.allocate_and_write(&ctx.device, &tex.pixels, 16, timeline_value)?;
        let gpu_img = GpuImage::new(
            ctx,
            ImageDesc {
                width: tex.width,
                height: tex.height,
                mip_levels: 1,
                array_layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                format: vk::Format::R8G8B8A8_UNORM,
                usage: vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
                view_type: vk::ImageViewType::TYPE_2D,
                flags: vk::ImageCreateFlags::empty(),
                aspect: vk::ImageAspectFlags::COLOR,
            },
        )?;
        record_rgba8_upload_at_offset(
            &ctx.device,
            cmd,
            allocation.buffer,
            allocation.offset,
            gpu_img.image,
            tex.width,
            tex.height,
        );
        let old = self.textures.insert(texture_id, gpu_img);
        Ok((allocation, old))
    }

    #[must_use]
    pub fn resolve_slot(
        &self,
        slot: Option<TextureSlot>,
        is_normal: bool,
    ) -> (vk::ImageView, vk::Sampler, bool) {
        if let Some(slot) = slot
            && let Some(img) = self.textures.get(&slot.texture_id)
        {
            let sampler =
                self.samplers[wrap_index(slot.address_mode_u)][wrap_index(slot.address_mode_v)];
            return (img.view, sampler, true);
        }
        let fallback = if is_normal {
            &self.fallback_normal
        } else {
            &self.fallback_white
        };
        let default_sampler =
            self.samplers[wrap_index(WrapMode::Repeat)][wrap_index(WrapMode::Repeat)];
        (fallback.view, default_sampler, false)
    }

    #[must_use]
    pub fn resolve_matcap(&self, texture_id: Option<u32>) -> (vk::ImageView, vk::Sampler) {
        let clamp =
            self.samplers[wrap_index(WrapMode::ClampToEdge)][wrap_index(WrapMode::ClampToEdge)];
        if let Some(id) = texture_id
            && let Some(img) = self.textures.get(&id)
        {
            return (img.view, clamp);
        }
        (self.fallback_matcap.view, clamp)
    }

    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        let user_bytes: u64 = self.textures.values().map(|img| img.size).sum();
        user_bytes
            + self.fallback_white.size
            + self.fallback_normal.size
            + self.fallback_matcap.size
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        for img in self.textures.values_mut() {
            img.destroy(device);
        }
        self.textures.clear();
        self.fallback_white.destroy(device);
        self.fallback_normal.destroy(device);
        self.fallback_matcap.destroy(device);
        for row in &mut self.samplers {
            for sampler in row {
                if *sampler != vk::Sampler::null() {
                    unsafe { device.destroy_sampler(*sampler, None) };
                    *sampler = vk::Sampler::null();
                }
            }
        }
    }
}

const fn wrap_index(mode: WrapMode) -> usize {
    match mode {
        WrapMode::ClampToEdge => 0,
        WrapMode::Repeat => 1,
        WrapMode::MirroredRepeat => 2,
    }
}

fn record_rgba8_upload(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    staging: vk::Buffer,
    image: vk::Image,
    width: u32,
    height: u32,
) {
    record_rgba8_upload_at_offset(device, cmd, staging, 0, image, width, height);
}

fn record_rgba8_upload_at_offset(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    staging: vk::Buffer,
    buffer_offset: vk::DeviceSize,
    image: vk::Image,
    width: u32,
    height: u32,
) {
    cmd_transition_image(
        device,
        cmd,
        ImageBarrierDesc {
            image,
            aspect: vk::ImageAspectFlags::COLOR,
            src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
            src_access: vk::AccessFlags2::NONE,
            dst_stage: vk::PipelineStageFlags2::COPY,
            dst_access: vk::AccessFlags2::TRANSFER_WRITE,
            old_layout: vk::ImageLayout::UNDEFINED,
            new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            mip_levels: 1,
            array_layers: 1,
        },
    );
    let region = vk::BufferImageCopy::default()
        .buffer_offset(buffer_offset)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        })
        .image_extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        });
    unsafe {
        device.cmd_copy_buffer_to_image(
            cmd,
            staging,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            std::slice::from_ref(&region),
        );
    }
    cmd_transition_image(
        device,
        cmd,
        ImageBarrierDesc {
            image,
            aspect: vk::ImageAspectFlags::COLOR,
            src_stage: vk::PipelineStageFlags2::COPY,
            src_access: vk::AccessFlags2::TRANSFER_WRITE,
            dst_stage: vk::PipelineStageFlags2::FRAGMENT_SHADER,
            dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
            old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            mip_levels: 1,
            array_layers: 1,
        },
    );
}

fn create_and_record_rgba8_upload(
    ctx: &DeviceContext,
    cmd: vk::CommandBuffer,
    tex: &TextureRgba8,
) -> RenderResult<(GpuImage, GpuBuffer)> {
    let image = GpuImage::new(
        ctx,
        ImageDesc {
            width: tex.width,
            height: tex.height,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R8G8B8A8_UNORM,
            usage: vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
            aspect: vk::ImageAspectFlags::COLOR,
        },
    )?;

    let staging = GpuBuffer::new(
        ctx,
        tex.pixels.len() as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    staging.write_bytes(&ctx.device, &tex.pixels)?;
    record_rgba8_upload(
        &ctx.device,
        cmd,
        staging.buffer,
        image.image,
        tex.width,
        tex.height,
    );
    Ok((image, staging))
}

fn upload_rgba8_image_with_submit<F>(
    ctx: &DeviceContext,
    submit: &mut F,
    tex: &TextureRgba8,
) -> RenderResult<GpuImage>
where
    F: FnMut(&mut dyn FnMut(vk::CommandBuffer)) -> RenderResult<()>,
{
    let image = GpuImage::new(
        ctx,
        ImageDesc {
            width: tex.width,
            height: tex.height,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R8G8B8A8_UNORM,
            usage: vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
            aspect: vk::ImageAspectFlags::COLOR,
        },
    )?;

    let mut staging = GpuBuffer::new(
        ctx,
        tex.pixels.len() as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    staging.write_bytes(&ctx.device, &tex.pixels)?;

    let upload_res = submit(&mut |cmd| {
        record_rgba8_upload(
            &ctx.device,
            cmd,
            staging.buffer,
            image.image,
            tex.width,
            tex.height,
        );
    });

    staging.destroy(&ctx.device);
    upload_res?;
    Ok(image)
}
