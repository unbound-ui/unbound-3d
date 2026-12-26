use ash::vk;
use serde::{Deserialize, Serialize};

use unbound_3d_render::error::{RenderError, RenderResult};
use unbound_3d_render::math::{cross3, dot3, normalize3};
use unbound_3d_render::vk_helpers::{
    DeviceContext, GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image,
    submit_one_time,
};

const BRDF_LUT_SIZE: u32 = 64;
const PREFILTER_BASE_SIZE: u32 = 32;
const PREFILTER_MIP_LEVELS: u32 = 5;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SkyIblParams {
    pub sun_direction: [f32; 3],
    pub sun_intensity: f32,
    pub zenith_color: [f32; 3],
    pub horizon_color: [f32; 3],
    pub ground_color: [f32; 3],
    pub sun_color: [f32; 3],
    pub ambient_scale: f32,
}

impl SkyIblParams {
    #[must_use]
    pub fn from_sun_direction(sun_direction: [f32; 3], sun_intensity: f32) -> Self {
        let dir = normalize3(sun_direction, [0.0, 1.0, 0.0]);
        let sun_elev = dir[1];
        let day_factor = smoothstep(-0.12, 0.32, sun_elev);
        let twilight_factor =
            smoothstep(-0.22, 0.05, sun_elev) * (1.0 - smoothstep(0.08, 0.50, sun_elev));
        let sun_above = smoothstep(-0.04, 0.04, sun_elev);

        let air_mass = 1.0 / (sun_elev.max(0.0) + 0.14);
        let transmittance = [
            (-0.058 * air_mass * 0.55).exp(),
            (-0.135 * air_mass * 0.55).exp(),
            (-0.331 * air_mass * 0.55).exp(),
        ];

        let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ]
        };

        let base_zenith = lerp3([0.015, 0.022, 0.055], [0.16, 0.42, 0.96], day_factor);
        let zenith_color = [
            base_zenith[0] + 0.08 * twilight_factor,
            base_zenith[1] + 0.12 * twilight_factor,
            base_zenith[2] + 0.24 * twilight_factor,
        ];

        let base_horizon = lerp3([0.030, 0.038, 0.070], [0.58, 0.74, 0.92], day_factor);
        let horizon_color = [
            base_horizon[0] + 1.35 * twilight_factor,
            base_horizon[1] + 0.52 * twilight_factor,
            base_horizon[2] + 0.18 * twilight_factor,
        ];

        let ground_scale = 0.14 + 0.86 * day_factor;
        let ground_color = [
            0.16 * ground_scale * (0.45 + 0.55 * transmittance[0]),
            0.15 * ground_scale * (0.45 + 0.55 * transmittance[1]),
            0.14 * ground_scale * (0.45 + 0.55 * transmittance[2]),
        ];

        let sun_color = [
            transmittance[0] * 3.8 * sun_above,
            transmittance[1] * 3.8 * sun_above,
            transmittance[2] * 3.8 * sun_above,
        ];

        Self {
            sun_direction,
            sun_intensity,
            zenith_color,
            horizon_color,
            ground_color,
            sun_color,
            ambient_scale: 1.0,
        }
    }

    pub fn validate(&self) -> RenderResult<()> {
        if !self.sun_direction.iter().all(|v| v.is_finite()) {
            return Err(RenderError::InvalidInput(
                "sky IBL sun_direction must contain only finite values".to_owned(),
            ));
        }
        let len_sq = dot3(self.sun_direction, self.sun_direction);
        if !len_sq.is_finite() || len_sq <= 1e-12 {
            return Err(RenderError::InvalidInput(
                "sky IBL sun_direction must be non-zero".to_owned(),
            ));
        }
        if !self.sun_intensity.is_finite() || self.sun_intensity < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "sky IBL sun_intensity ({}) must be finite and >= 0.0",
                self.sun_intensity
            )));
        }
        if !self.ambient_scale.is_finite() || self.ambient_scale < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "sky IBL ambient_scale ({}) must be finite and >= 0.0",
                self.ambient_scale
            )));
        }
        for (label, color) in [
            ("zenith_color", self.zenith_color),
            ("horizon_color", self.horizon_color),
            ("ground_color", self.ground_color),
            ("sun_color", self.sun_color),
        ] {
            if !color.iter().all(|c| c.is_finite() && *c >= 0.0) {
                return Err(RenderError::InvalidInput(format!(
                    "sky IBL {label} ({color:?}) must be finite and >= 0.0"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkyIblSummary {
    pub zenith_radiance: [f32; 3],
    pub horizon_radiance: [f32; 3],
    pub sun_dir_radiance: [f32; 3],
    pub ground_radiance: [f32; 3],
}

#[must_use]
pub fn evaluate_sky_ibl_radiance(params: &SkyIblParams, dir: [f32; 3]) -> [f32; 3] {
    let d = normalize3(dir, [0.0, 1.0, 0.0]);
    let sun_dir = normalize3(params.sun_direction, [0.0, 1.0, 0.0]);
    let cos_sun = dot3(d, sun_dir).clamp(-1.0, 1.0);
    let sun_lobe = cos_sun.max(0.0).powi(12) * 0.85 + cos_sun.max(0.0).powi(4) * 0.15;

    let up_t = d[1].clamp(0.0, 1.0);
    let horizon_t = (1.0 - up_t).powf(2.4);
    let upper = [
        params.zenith_color[0] + (params.horizon_color[0] - params.zenith_color[0]) * horizon_t,
        params.zenith_color[1] + (params.horizon_color[1] - params.zenith_color[1]) * horizon_t,
        params.zenith_color[2] + (params.horizon_color[2] - params.zenith_color[2]) * horizon_t,
    ];

    let ground_t = smoothstep(0.0, 0.45, (-d[1]).max(0.0));
    let lower = [
        params.horizon_color[0] + (params.ground_color[0] - params.horizon_color[0]) * ground_t,
        params.horizon_color[1] + (params.ground_color[1] - params.horizon_color[1]) * ground_t,
        params.horizon_color[2] + (params.ground_color[2] - params.horizon_color[2]) * ground_t,
    ];

    let hemi = smoothstep(-0.04, 0.04, d[1]);
    let base = [
        lower[0] + (upper[0] - lower[0]) * hemi,
        lower[1] + (upper[1] - lower[1]) * hemi,
        lower[2] + (upper[2] - lower[2]) * hemi,
    ];

    let scale = params.sun_intensity.max(0.0) * params.ambient_scale.max(0.0);
    let sun_weight = sun_lobe * hemi;
    [
        ((base[0] + params.sun_color[0] * sun_weight) * scale).max(0.0),
        ((base[1] + params.sun_color[1] * sun_weight) * scale).max(0.0),
        ((base[2] + params.sun_color[2] * sun_weight) * scale).max(0.0),
    ]
}

#[must_use]
pub fn sample_sky_ibl_summary(params: &SkyIblParams) -> SkyIblSummary {
    let sun_dir = normalize3(params.sun_direction, [0.0, 1.0, 0.0]);
    let horiz_dir = normalize3([sun_dir[0], 0.0, sun_dir[2]], [0.0, 0.0, -1.0]);
    SkyIblSummary {
        zenith_radiance: evaluate_sky_ibl_radiance(params, [0.0, 1.0, 0.0]),
        horizon_radiance: evaluate_sky_ibl_radiance(params, horiz_dir),
        sun_dir_radiance: evaluate_sky_ibl_radiance(params, sun_dir),
        ground_radiance: evaluate_sky_ibl_radiance(params, [0.0, -1.0, 0.0]),
    }
}

pub struct ProceduralIblResources {
    pub brdf_lut: GpuImage,
    pub brdf_sampler: vk::Sampler,
    pub prefilter_env: GpuImage,
    pub env_sampler: vk::Sampler,
}

impl ProceduralIblResources {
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
        let (cube_data, cube_regions) = generate_prefilter_cubemap_f16(
            PREFILTER_BASE_SIZE,
            PREFILTER_MIP_LEVELS,
            eval_studio_radiance,
        );
        Self::create_with_cubemap_data(ctx, submit, &cube_data, &cube_regions)
    }

    pub fn create_from_sky(
        ctx: &DeviceContext,
        command_pool: vk::CommandPool,
        params: &SkyIblParams,
    ) -> RenderResult<Self> {
        Self::create_from_sky_with_submit(
            ctx,
            &mut |record| {
                submit_one_time(ctx, command_pool, |cmd| {
                    record(cmd);
                    Ok(())
                })
            },
            params,
        )
    }

    pub fn create_from_sky_with_submit<F>(
        ctx: &DeviceContext,
        submit: &mut F,
        params: &SkyIblParams,
    ) -> RenderResult<Self>
    where
        F: FnMut(&mut dyn FnMut(vk::CommandBuffer)) -> RenderResult<()>,
    {
        params.validate()?;
        let (cube_data, cube_regions) =
            generate_prefilter_cubemap_f16(PREFILTER_BASE_SIZE, PREFILTER_MIP_LEVELS, |dir| {
                evaluate_sky_ibl_radiance(params, dir)
            });
        Self::create_with_cubemap_data(ctx, submit, &cube_data, &cube_regions)
    }

    pub fn update_prefilter_from_sky(
        &self,
        ctx: &DeviceContext,
        command_pool: vk::CommandPool,
        params: &SkyIblParams,
    ) -> RenderResult<()> {
        self.update_prefilter_from_sky_with_submit(
            ctx,
            &mut |record| {
                submit_one_time(ctx, command_pool, |cmd| {
                    record(cmd);
                    Ok(())
                })
            },
            params,
        )
    }

    pub fn update_prefilter_from_sky_with_submit<F>(
        &self,
        ctx: &DeviceContext,
        submit: &mut F,
        params: &SkyIblParams,
    ) -> RenderResult<()>
    where
        F: FnMut(&mut dyn FnMut(vk::CommandBuffer)) -> RenderResult<()>,
    {
        params.validate()?;
        let (cube_data, cube_regions) =
            generate_prefilter_cubemap_f16(PREFILTER_BASE_SIZE, PREFILTER_MIP_LEVELS, |dir| {
                evaluate_sky_ibl_radiance(params, dir)
            });
        let cube_bytes: &[u8] = bytemuck::cast_slice(&cube_data);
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
                    image: self.prefilter_env.image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    src_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                    dst_stage: vk::PipelineStageFlags2::COPY,
                    dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                    old_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    mip_levels: PREFILTER_MIP_LEVELS,
                    array_layers: 6,
                },
            );
            unsafe {
                ctx.device.cmd_copy_buffer_to_image(
                    cmd,
                    cube_staging.buffer,
                    self.prefilter_env.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &cube_regions,
                );
            }
            cmd_transition_image(
                &ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: self.prefilter_env.image,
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
        cube_staging.destroy(&ctx.device);
        upload_res
    }

    fn create_with_cubemap_data<F>(
        ctx: &DeviceContext,
        submit: &mut F,
        cube_data: &[u16],
        cube_regions: &[vk::BufferImageCopy],
    ) -> RenderResult<Self>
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

        let cube_bytes: &[u8] = bytemuck::cast_slice(cube_data);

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
                    cube_regions,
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

    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        self.brdf_lut.size + self.prefilter_env.size
    }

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

fn eval_studio_radiance(dir: [f32; 3]) -> [f32; 3] {
    let d = normalize3(dir, [0.0, 1.0, 0.0]);
    let up_t = (d[1] * 0.5 + 0.5).clamp(0.0, 1.0);

    let base_r = 0.14 + 0.34 * up_t;
    let base_g = 0.15 + 0.36 * up_t;
    let base_b = 0.18 + 0.42 * up_t;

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
        0 => [1.0, -v, -u],
        1 => [-1.0, -v, u],
        2 => [u, 1.0, v],
        3 => [u, -1.0, -v],
        4 => [u, -v, 1.0],
        _ => [-u, -v, -1.0],
    };
    normalize3(dir, [0.0, 1.0, 0.0])
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() <= 1e-12 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn generate_prefilter_cubemap_f16<F>(
    base_size: u32,
    mip_levels: u32,
    eval_radiance: F,
) -> (Vec<u16>, Vec<vk::BufferImageCopy>)
where
    F: Fn([f32; 3]) -> [f32; 3],
{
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
                        eval_radiance(n)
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
                                let rad = eval_radiance(l);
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
                            eval_radiance(n)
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

#[cfg(test)]
mod tests {
    use super::{SkyIblParams, evaluate_sky_ibl_radiance, sample_sky_ibl_summary};

    #[test]
    fn sky_ibl_params_validate_rejects_invalid_inputs() {
        assert!(
            SkyIblParams::from_sun_direction([0.0, 0.0, 0.0], 1.0)
                .validate()
                .is_err()
        );
        assert!(
            SkyIblParams::from_sun_direction([f32::NAN, 1.0, 0.0], 1.0)
                .validate()
                .is_err()
        );
        assert!(
            SkyIblParams::from_sun_direction([0.0, 1.0, 0.0], -0.5)
                .validate()
                .is_err()
        );
        assert!(
            SkyIblParams::from_sun_direction([0.2, 0.9, -0.3], 1.0)
                .validate()
                .is_ok()
        );
    }

    #[test]
    fn sky_ibl_tracks_sun_elevation_and_azimuth_without_nan() {
        let noon = SkyIblParams::from_sun_direction([0.1, 0.95, -0.3], 1.0);
        let sunset = SkyIblParams::from_sun_direction([0.1, 0.08, -0.99], 1.0);
        let noon_sum = sample_sky_ibl_summary(&noon);
        let sunset_sum = sample_sky_ibl_summary(&sunset);

        for sample in [
            noon_sum.zenith_radiance,
            noon_sum.horizon_radiance,
            noon_sum.sun_dir_radiance,
            noon_sum.ground_radiance,
            sunset_sum.zenith_radiance,
            sunset_sum.horizon_radiance,
            sunset_sum.sun_dir_radiance,
            sunset_sum.ground_radiance,
        ] {
            assert!(sample.iter().all(|c| c.is_finite() && *c >= 0.0));
        }

        assert!(noon_sum.zenith_radiance[2] > noon_sum.zenith_radiance[0]);
        assert!(sunset_sum.horizon_radiance[0] > sunset_sum.horizon_radiance[2]);
        let noon_rb = noon_sum.horizon_radiance[0] / noon_sum.horizon_radiance[2].max(1e-4);
        let sunset_rb = sunset_sum.horizon_radiance[0] / sunset_sum.horizon_radiance[2].max(1e-4);
        assert!(sunset_rb > noon_rb);

        let east_sun = SkyIblParams::from_sun_direction([0.85, 0.45, -0.25], 1.0);
        let west_sun = SkyIblParams::from_sun_direction([-0.85, 0.45, -0.25], 1.0);
        let east_at_pos_x = evaluate_sky_ibl_radiance(&east_sun, [0.85, 0.45, -0.25]);
        let east_at_neg_x = evaluate_sky_ibl_radiance(&east_sun, [-0.85, 0.45, -0.25]);
        let west_at_neg_x = evaluate_sky_ibl_radiance(&west_sun, [-0.85, 0.45, -0.25]);
        assert!(east_at_pos_x[0] > east_at_neg_x[0]);
        assert!(west_at_neg_x[0] > east_at_neg_x[0]);
    }
}
