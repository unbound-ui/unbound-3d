//! 程序化棚拍 IBL 资源生成与上传：
//! 1. 预积分 Split-Sum 2D BRDF LUT（`64x64`, `R16G16_SFLOAT`）；
//! 2. 程序化棚拍三点柔光箱预滤波环境 Cubemap（`32x32x6`, 5 级 mip, `R16G16B16A16_SFLOAT`）。
//!
//! 外部 HDRI/Cubemap 注入接口可通过 [`ProceduralIblResources`] 同构替换，为 `EnvironmentSource::ExternalCubemap` 预留无缝扩展路径。

use ash::vk;

use unbound_3d_render::error::RenderResult;
use unbound_3d_render::math::{cross3, dot3, normalize3};
use unbound_3d_render::vk_helpers::{
    DeviceContext, GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image,
    submit_one_time,
};

/// 预积分 BRDF LUT 分辨率。
const BRDF_LUT_SIZE: u32 = 64;
/// 预滤波棚拍环境 Cubemap 基础面分辨率。
const PREFILTER_BASE_SIZE: u32 = 32;
/// 预滤波棚拍环境 Cubemap Mip 级数（对应着色器 `MAX_PREFILTER_LOD = 4.0`）。
const PREFILTER_MIP_LEVELS: u32 = 5;

/// 程序化棚拍 IBL GPU 资源包。
pub struct ProceduralIblResources {
    /// 2D 预积分 BRDF LUT 图像（`R16G16_SFLOAT`）。
    pub brdf_lut: GpuImage,
    /// BRDF LUT 钳制线性采样器。
    pub brdf_sampler: vk::Sampler,
    /// 预滤波环境 Cubemap 图像（`R16G16B16A16_SFLOAT`, 5 级 mip）。
    pub prefilter_env: GpuImage,
    /// 环境 Cubemap 三线性采样器。
    pub env_sampler: vk::Sampler,
}

impl ProceduralIblResources {
    /// 生成程序化棚拍 BRDF LUT 与预滤波环境 Cubemap 并上传至 GPU。
    pub fn create(ctx: &DeviceContext, command_pool: vk::CommandPool) -> RenderResult<Self> {
        Self::create_with_submit(ctx, &mut |record| {
            submit_one_time(ctx, command_pool, |cmd| {
                record(cmd);
                Ok(())
            })
        })
    }

    /// 通过外部加锁一次性命令提交器生成并上传程序化棚拍 IBL 资源（供宿主集成零队列冲突调用）。
    pub fn create_with_submit<F>(ctx: &DeviceContext, submit: &mut F) -> RenderResult<Self>
    where
        F: FnMut(&mut dyn FnMut(vk::CommandBuffer)) -> RenderResult<()>,
    {
        let brdf_data = generate_brdf_lut_f16(BRDF_LUT_SIZE);
        let brdf_bytes: &[u8] = bytemuck::cast_slice(&brdf_data);

        let brdf_lut = GpuImage::new(
            ctx,
            ImageDesc {
                width: BRDF_LUT_SIZE,
                height: BRDF_LUT_SIZE,
                mip_levels: 1,
                array_layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                format: vk::Format::R16G16_SFLOAT,
                usage: vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
                view_type: vk::ImageViewType::TYPE_2D,
                flags: vk::ImageCreateFlags::empty(),
                aspect: vk::ImageAspectFlags::COLOR,
            },
        )?;

        let (cube_data, cube_regions) =
            generate_studio_prefilter_cubemap_f16(PREFILTER_BASE_SIZE, PREFILTER_MIP_LEVELS);
        let cube_bytes: &[u8] = bytemuck::cast_slice(&cube_data);

        let prefilter_env = GpuImage::new(
            ctx,
            ImageDesc {
                width: PREFILTER_BASE_SIZE,
                height: PREFILTER_BASE_SIZE,
                mip_levels: PREFILTER_MIP_LEVELS,
                array_layers: 6,
                samples: vk::SampleCountFlags::TYPE_1,
                format: vk::Format::R16G16B16A16_SFLOAT,
                usage: vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
                view_type: vk::ImageViewType::CUBE,
                flags: vk::ImageCreateFlags::CUBE_COMPATIBLE,
                aspect: vk::ImageAspectFlags::COLOR,
            },
        )?;

        let mut brdf_staging = GpuBuffer::new(
            ctx,
            brdf_bytes.len() as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        brdf_staging.write_bytes(&ctx.device, brdf_bytes)?;

        let mut cube_staging = GpuBuffer::new(
            ctx,
            cube_bytes.len() as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        cube_staging.write_bytes(&ctx.device, cube_bytes)?;

        let upload_res = submit(&mut |cmd| {
            cmd_transition_image(
                &ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: brdf_lut.image,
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
            let brdf_region = vk::BufferImageCopy::default()
                .buffer_offset(0)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: BRDF_LUT_SIZE,
                    height: BRDF_LUT_SIZE,
                    depth: 1,
                });
            unsafe {
                ctx.device.cmd_copy_buffer_to_image(
                    cmd,
                    brdf_staging.buffer,
                    brdf_lut.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    std::slice::from_ref(&brdf_region),
                );
            }
            cmd_transition_image(
                &ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: brdf_lut.image,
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

            cmd_transition_image(
                &ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: prefilter_env.image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                    src_access: vk::AccessFlags2::NONE,
                    dst_stage: vk::PipelineStageFlags2::COPY,
                    dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    mip_levels: PREFILTER_MIP_LEVELS,
                    array_layers: 6,
                },
            );
            unsafe {
                ctx.device.cmd_copy_buffer_to_image(
                    cmd,
                    cube_staging.buffer,
                    prefilter_env.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &cube_regions,
                );
            }
            cmd_transition_image(
                &ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: prefilter_env.image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::COPY,
                    src_access: vk::AccessFlags2::TRANSFER_WRITE,
                    dst_stage: vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                    old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    mip_levels: PREFILTER_MIP_LEVELS,
                    array_layers: 6,
                },
            );
        });

        brdf_staging.destroy(&ctx.device);
        cube_staging.destroy(&ctx.device);
        upload_res?;

        let brdf_sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        let brdf_sampler = unsafe { ctx.device.create_sampler(&brdf_sampler_info, None)? };

        let env_sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .min_lod(0.0)
            .max_lod((PREFILTER_MIP_LEVELS - 1) as f32);
        let env_sampler = unsafe { ctx.device.create_sampler(&env_sampler_info, None)? };

        Ok(Self {
            brdf_lut,
            brdf_sampler,
            prefilter_env,
            env_sampler,
        })
    }

    /// 返回 IBL 纹理占用的显存字节数。
    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        self.brdf_lut.size + self.prefilter_env.size
    }

    /// 显式销毁所有 IBL GPU 资源。
    pub fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            if self.brdf_sampler != vk::Sampler::null() {
                device.destroy_sampler(self.brdf_sampler, None);
                self.brdf_sampler = vk::Sampler::null();
            }
            if self.env_sampler != vk::Sampler::null() {
                device.destroy_sampler(self.env_sampler, None);
                self.env_sampler = vk::Sampler::null();
            }
        }
        self.brdf_lut.destroy(device);
        self.prefilter_env.destroy(device);
    }
}

/// IEEE 754 `f32` 转 `f16`（半精度无符号位表示），供 `R16G16_SFLOAT` / `R16G16B16A16_SFLOAT` 上传。
#[must_use]
pub fn f32_to_f16(value: f32) -> u16 {
    if value == 0.0 {
        return 0x0000;
    }
    if value.is_nan() {
        return 0x7e00;
    }
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x007f_ffff;

    if exp <= 0 {
        if exp < -10 {
            return 0x0000;
        }
        let m = (mant | 0x0080_0000) >> (1 - exp);
        let rounded = ((m + 0x1000) >> 13) as u16;
        if rounded == 0 {
            return 0x0000;
        }
        return sign | rounded;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    let rounded_mant = (mant + 0x1000) >> 13;
    if rounded_mant >= 0x0400 {
        let next_exp = exp + 1;
        if next_exp >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((exp as u16) << 10) | (rounded_mant as u16)
}

fn radical_inverse_vdc(mut bits: u32) -> f32 {
    bits = bits.rotate_right(16);
    bits = ((bits & 0x5555_5555) << 1) | ((bits & 0xAAAA_AAAA) >> 1);
    bits = ((bits & 0x3333_3333) << 2) | ((bits & 0xCCCC_CCCC) >> 2);
    bits = ((bits & 0x0F0F_0F0F) << 4) | ((bits & 0xF0F0_F0F0) >> 4);
    bits = ((bits & 0x00FF_00FF) << 8) | ((bits & 0xFF00_FF00) >> 8);
    (bits as f32) * 2.328_306_4e-10
}

fn hammersley(i: u32, n: u32) -> [f32; 2] {
    [(i as f32) / (n as f32), radical_inverse_vdc(i)]
}

fn importance_sample_ggx(xi: [f32; 2], n: [f32; 3], roughness: f32) -> [f32; 3] {
    let a = roughness * roughness;
    let phi = 2.0 * core::f32::consts::PI * xi[0];
    let cos_theta = ((1.0 - xi[1]) / (1.0 + (a * a - 1.0) * xi[1])).sqrt();
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();

    let hx = phi.cos() * sin_theta;
    let hy = phi.sin() * sin_theta;
    let hz = cos_theta;

    let up = if n[2].abs() < 0.999 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let tangent = normalize3(cross3(up, n), [1.0, 0.0, 0.0]);
    let bitangent = cross3(n, tangent);

    normalize3(
        [
            tangent[0] * hx + bitangent[0] * hy + n[0] * hz,
            tangent[1] * hx + bitangent[1] * hy + n[1] * hz,
            tangent[2] * hx + bitangent[2] * hy + n[2] * hz,
        ],
        n,
    )
}

fn geometry_schlick_ggx_ibl(ndotx: f32, roughness: f32) -> f32 {
    let k = (roughness * roughness) * 0.5;
    ndotx / (ndotx * (1.0 - k) + k).max(1e-5)
}

fn geometry_smith_ibl(ndotv: f32, ndotl: f32, roughness: f32) -> f32 {
    geometry_schlick_ggx_ibl(ndotv, roughness) * geometry_schlick_ggx_ibl(ndotl, roughness)
}

/// 生成 `size x size` 的 Split-Sum 2D BRDF LUT（每像素 2 个 `f16`：Scale 与 Bias）。
fn generate_brdf_lut_f16(size: u32) -> Vec<u16> {
    const SAMPLES: u32 = 64;
    let mut out = Vec::with_capacity((size * size * 2) as usize);

    for y in 0..size {
        let roughness = ((y as f32 + 0.5) / (size as f32)).clamp(0.04, 1.0);
        for x in 0..size {
            let ndotv = ((x as f32 + 0.5) / (size as f32)).clamp(0.001, 1.0);
            let v = [(1.0 - ndotv * ndotv).max(0.0).sqrt(), 0.0, ndotv];
            let n = [0.0, 0.0, 1.0];

            let mut a = 0.0_f32;
            let mut b = 0.0_f32;
            for i in 0..SAMPLES {
                let xi = hammersley(i, SAMPLES);
                let h = importance_sample_ggx(xi, n, roughness);
                let vdoth = dot3(v, h);
                let l = normalize3(
                    [
                        2.0 * vdoth * h[0] - v[0],
                        2.0 * vdoth * h[1] - v[1],
                        2.0 * vdoth * h[2] - v[2],
                    ],
                    n,
                );
                let ndotl = l[2].max(0.0);
                let ndoth = h[2].max(0.0);
                let vdoth_pos = vdoth.max(0.0);

                if ndotl > 0.0 {
                    let g = geometry_smith_ibl(ndotv, ndotl, roughness);
                    let g_vis = (g * vdoth_pos) / (ndoth * ndotv).max(1e-5);
                    let fc = (1.0 - vdoth_pos).powi(5);
                    a += (1.0 - fc) * g_vis;
                    b += fc * g_vis;
                }
            }

            let inv = 1.0 / (SAMPLES as f32);
            out.push(f32_to_f16((a * inv).clamp(0.0, 1.0)));
            out.push(f32_to_f16((b * inv).clamp(0.0, 1.0)));
        }
    }
    out
}

/// 评估程序化棚拍三点柔光箱辐射度（线性 HDR 空间）。
fn eval_studio_radiance(dir: [f32; 3]) -> [f32; 3] {
    let d = normalize3(dir, [0.0, 1.0, 0.0]);
    let up_t = (d[1] * 0.5 + 0.5).clamp(0.0, 1.0);

    // 柔和棚拍穹顶渐变（地面中性暖灰 -> 顶部中性微冷白）。
    let base_r = 0.14 + 0.34 * up_t;
    let base_g = 0.15 + 0.36 * up_t;
    let base_b = 0.18 + 0.42 * up_t;

    // 三盏棚拍柔光箱（主顶暖光、右侧冷补光、背侧轮廓光）。
    let key_dir = normalize3([0.55, 0.75, 0.45], [0.0, 1.0, 0.0]);
    let fill_dir = normalize3([-0.75, 0.35, 0.50], [0.0, 1.0, 0.0]);
    let rim_dir = normalize3([0.05, 0.45, -0.88], [0.0, 1.0, 0.0]);

    let key = dot3(d, key_dir).max(0.0).powi(10) * 3.4;
    let fill = dot3(d, fill_dir).max(0.0).powi(6) * 1.4;
    let rim = dot3(d, rim_dir).max(0.0).powi(8) * 1.8;

    [
        base_r + key * 1.05 + fill * 0.85 + rim * 0.95,
        base_g + key * 0.98 + fill * 0.95 + rim * 0.98,
        base_b + key * 0.90 + fill * 1.15 + rim * 1.10,
    ]
}

fn cubemap_face_dir(face: u32, u: f32, v: f32) -> [f32; 3] {
    let dir = match face {
        0 => [1.0, -v, -u],  // +X
        1 => [-1.0, -v, u],  // -X
        2 => [u, 1.0, v],    // +Y
        3 => [u, -1.0, -v],  // -Y
        4 => [u, -v, 1.0],   // +Z
        _ => [-u, -v, -1.0], // -Z
    };
    normalize3(dir, [0.0, 1.0, 0.0])
}

/// 生成程序化棚拍预滤波环境 Cubemap（各 Mip 按粗糙度 GGX 重要性采样卷积）。
fn generate_studio_prefilter_cubemap_f16(
    base_size: u32,
    mip_levels: u32,
) -> (Vec<u16>, Vec<vk::BufferImageCopy>) {
    let mut data: Vec<u16> = Vec::new();
    let mut regions: Vec<vk::BufferImageCopy> = Vec::new();

    for mip in 0..mip_levels {
        let size = (base_size >> mip).max(1);
        let roughness = if mip_levels > 1 {
            (mip as f32) / ((mip_levels - 1) as f32)
        } else {
            0.0
        };
        let samples: u32 = if mip == 0 { 1 } else { 24 };
        let byte_offset = (data.len() * core::mem::size_of::<u16>()) as vk::DeviceSize;

        regions.push(
            vk::BufferImageCopy::default()
                .buffer_offset(byte_offset)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: mip,
                    base_array_layer: 0,
                    layer_count: 6,
                })
                .image_extent(vk::Extent3D {
                    width: size,
                    height: size,
                    depth: 1,
                }),
        );

        for face in 0..6_u32 {
            for y in 0..size {
                let v = ((y as f32 + 0.5) / (size as f32)) * 2.0 - 1.0;
                for x in 0..size {
                    let u = ((x as f32 + 0.5) / (size as f32)) * 2.0 - 1.0;
                    let n = cubemap_face_dir(face, u, v);

                    let color = if samples == 1 {
                        eval_studio_radiance(n)
                    } else {
                        let mut acc = [0.0_f32; 3];
                        let mut weight_sum = 0.0_f32;
                        for i in 0..samples {
                            let xi = hammersley(i, samples);
                            let h = importance_sample_ggx(xi, n, roughness.max(0.05));
                            let ndoth = dot3(n, h);
                            let l = normalize3(
                                [
                                    2.0 * ndoth * h[0] - n[0],
                                    2.0 * ndoth * h[1] - n[1],
                                    2.0 * ndoth * h[2] - n[2],
                                ],
                                n,
                            );
                            let w = dot3(n, l).max(0.0);
                            if w > 0.0 {
                                let rad = eval_studio_radiance(l);
                                acc[0] += rad[0] * w;
                                acc[1] += rad[1] * w;
                                acc[2] += rad[2] * w;
                                weight_sum += w;
                            }
                        }
                        if weight_sum > 1e-5 {
                            [
                                acc[0] / weight_sum,
                                acc[1] / weight_sum,
                                acc[2] / weight_sum,
                            ]
                        } else {
                            eval_studio_radiance(n)
                        }
                    };

                    data.push(f32_to_f16(color[0]));
                    data.push(f32_to_f16(color[1]));
                    data.push(f32_to_f16(color[2]));
                    data.push(f32_to_f16(1.0));
                }
            }
        }
    }

    (data, regions)
}
