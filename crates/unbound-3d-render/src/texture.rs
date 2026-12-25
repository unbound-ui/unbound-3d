//! PBR 纹理上传、1x1 缺省回退纹理、默认 MatCap 球面贴图与独立 U/V 寻址采样器缓存（完整支持 `MirroredRepeat`）。

use std::collections::BTreeMap;

use ash::vk;
use unbound_3d_core::{TextureSlot, WrapMode};

use crate::error::{RenderError, RenderResult};
use crate::helpers::generate_default_matcap_rgba8;
use crate::vk_helpers::{
    DeviceContext, GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image,
    submit_one_time,
};

/// CPU 端 RGBA8 原始像素纹理数据。
#[derive(Debug, Clone)]
pub struct TextureRgba8 {
    /// 纹理像素宽度。
    pub width: u32,
    /// 纹理像素高度。
    pub height: u32,
    /// 按行主序排列的 RGBA8 字节数组（长度须等于 `width * height * 4`）。
    pub pixels: Vec<u8>,
}

impl TextureRgba8 {
    /// 构造并校验 RGBA8 纹理数据。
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

/// GPU 纹理表与 3x3 独立 U/V 寻址采样器缓存。
pub struct TextureStore {
    textures: BTreeMap<u32, GpuImage>,
    fallback_white: GpuImage,
    fallback_normal: GpuImage,
    fallback_matcap: GpuImage,
    /// 按 `[u_idx][v_idx]` 索引的 9 个采样器（`ClampToEdge = 0, Repeat = 1, MirroredRepeat = 2`）。
    samplers: [[vk::Sampler; 3]; 3],
}

impl TextureStore {
    /// 初始化回退纹理（1x1 白图、1x1 平坦切线法线、64x64 默认 MatCap）与全部 9 种 `(WrapMode, WrapMode)` 采样器。
    pub fn create(ctx: &DeviceContext, command_pool: vk::CommandPool) -> RenderResult<Self> {
        Self::create_with_submit(ctx, &mut |record| {
            submit_one_time(ctx, command_pool, |cmd| {
                record(cmd);
                Ok(())
            })
        })
    }

    /// 通过外部加锁一次性命令提交器初始化回退纹理与全部采样器（供宿主集成零队列冲突调用）。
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

    /// 上传或替换指定逻辑 ID 的 RGBA8 纹理（统一按 `R8G8B8A8_UNORM` 存储，sRGB 解码由着色器按通道约定执行）。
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

    /// 通过外部一次性命令提交器上传或替换指定逻辑 ID 的 RGBA8 纹理。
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

    /// 在已有帧命令缓冲上录制 RGBA8 纹理上传，返回待延迟回收的暂存缓冲与被替换旧图像。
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

    /// 解析材质纹理槽位对应的图像视图、独立 U/V 寻址采样器及是否命中有效用户纹理。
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

    /// 解析单槽 `MatCap` 纹理视图与钳制采样器（未指定或未命中时回退内置陶瓷球面 MatCap）。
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

    /// 返回全部用户纹理与回退纹理占用的显存字节数。
    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        let user_bytes: u64 = self.textures.values().map(|img| img.size).sum();
        user_bytes
            + self.fallback_white.size
            + self.fallback_normal.size
            + self.fallback_matcap.size
    }

    /// 显式销毁全部纹理与采样器。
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
        .buffer_offset(0)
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
