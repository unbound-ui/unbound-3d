//! 256 字节静态内联 PBR 材质槽位（[`PbrMaterialSlot`]）与位标志契约。
//!
//! 严格对齐 `#207` 决策 2 冻结布局，直接复用 [`crate::VulkanBindlessPool`] 现已预分配的 256B 材质槽位：
//! - `0..80`：100% 保持既有 80B `MaterialUniform` 字节偏移与语义不变；
//! - `80..128`：Clearcoat 清漆扩展（48B）；
//! - `128..176`：Subsurface Scattering 次表面散射扩展（48B）；
//! - `176..224`：Anisotropy 各向异性扩展（48B）；
//! - `224..256`：Tail 折射内联与未来保留槽位（32B）。
//!
//! `extra_flags.y`（经 `asuint` 读取）承载 `material_flags: u32` 位掩码；
//! 普通 PBR 材质满足 `(material_flags & 0x07u) == 0u`，在着色器中零开销早退，
//! 完全不读取 `80..224` 区间，也不执行任何扩展贴图采样或 BRDF ALU。

use bytemuck::{Pod, Zeroable};
use unbound_3d_core::{AlphaMode, PbrMaterial, TextureSlot};

use crate::math::canonicalize_zero;

/// 材质位标志 `bit 0`：启用清漆（Clearcoat）双层高光扩展。
pub const MAT_FLAG_CLEARCOAT: u32 = 1 << 0;
/// 材质位标志 `bit 1`：启用次表面散射（Subsurface Scattering / SSS）扩展。
pub const MAT_FLAG_SUBSURFACE: u32 = 1 << 1;
/// 材质位标志 `bit 2`：启用各向异性（Anisotropy）微表面高光扩展。
pub const MAT_FLAG_ANISOTROPY: u32 = 1 << 2;
/// 材质位标志 `bit 3`：允许接收 Clustered Forward 贴花（默认场景材质置 `1`）。
pub const MAT_FLAG_RECEIVE_DECALS: u32 = 1 << 3;
/// 材质位标志 `bit 4`：启用 `224..240` 内联折射参数块。
pub const MAT_FLAG_TRANSMISSION_INLINE: u32 = 1 << 4;

/// 高级 PBR 扩展早退掩码（`Clearcoat | Subsurface | Anisotropy`，即 `0x07`）。
pub const MAT_FLAGS_PBR_EXT_MASK: u32 =
    MAT_FLAG_CLEARCOAT | MAT_FLAG_SUBSURFACE | MAT_FLAG_ANISOTROPY;

/// 预留外链扩展块索引哨兵值（`0xFFFF_FFFF` 表示无外链扩展块）。
pub const MAT_EXT_BLOCK_NONE: u32 = u32::MAX;

/// 无效/未绑定扩展贴图或采样器句柄哨兵值（与 `unbound.bindless` 的 `0xFFFF_FFFF` 严格一致）。
pub const MAT_TEX_HANDLE_NONE: u32 = u32::MAX;

/// 256 字节静态内联 PBR 材质槽位（16 字节对齐，Rust 与 Slang 逐字节一致）。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PbrMaterialSlot {
    // --- 0..80: 100% 兼容既有 MaterialUniform ---
    /// 线性/sRGB 基础反照率 RGBA（偏移 `0`）。
    pub base_color: [f32; 4],
    /// `[emissive_r, emissive_g, emissive_b, emissive_strength]`（偏移 `16`）。
    pub emissive_strength: [f32; 4],
    /// `[metallic, roughness, normal_scale, occlusion_strength]`（偏移 `32`）。
    pub pbr_params: [f32; 4],
    /// `[alpha_cutoff, has_base_color, has_normal, has_orm]`（偏移 `48`）。
    pub alpha_flags: [f32; 4],
    /// `[has_emissive, asfloat(material_flags), asfloat(ext_block_index), reserved]`（偏移 `64`）。
    pub extra_flags: [f32; 4],

    // --- 80..128: Clearcoat (48B) ---
    /// `[factor, roughness, ior, normal_scale]`（偏移 `80`）。
    pub clearcoat_params: [f32; 4],
    /// `[factor_tex, roughness_tex, normal_tex, sampler_idx]`（偏移 `96`）。
    pub clearcoat_tex_handles: [u32; 4],
    /// `[tint_r, tint_g, tint_b, reserved]`（偏移 `112`）。
    pub clearcoat_tint_pad: [f32; 4],

    // --- 128..176: Subsurface Scattering (48B) ---
    /// `[scatter_r, scatter_g, scatter_b, strength]`（偏移 `128`）。
    pub sss_color_strength: [f32; 4],
    /// `[thickness_scale, distortion, power, ambient_scatter]`（偏移 `144`）。
    pub sss_params: [f32; 4],
    /// `[thickness_tex, profile_lut_tex, sampler_idx, profile_id]`（偏移 `160`）。
    pub sss_tex_handles: [u32; 4],

    // --- 176..224: Anisotropy (48B) ---
    /// `[strength, rotation_cos, rotation_sin, tangent_uv_channel]`（偏移 `176`）。
    pub anisotropy_params: [f32; 4],
    /// `[anisotropy_tex, direction_tex, sampler_idx, reserved]`（偏移 `192`）。
    pub anisotropy_tex_handles: [u32; 4],
    /// 保留给未来双层各向异性或法线偏移使用（偏移 `208`）。
    pub anisotropy_reserved: [f32; 4],

    // --- 224..256: Tail (32B) ---
    /// `[transmission, ior, thickness, attenuation_distance]`（偏移 `224`）。
    pub transmission_ext: [f32; 4],
    /// 保留给未来 Sheen / Iridescence 扩展（偏移 `240`）。
    pub reserved_tail: [f32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<PbrMaterialSlot>() == 256);
    assert!(core::mem::size_of::<PbrMaterialSlot>().is_multiple_of(16));
    assert!(core::mem::align_of::<PbrMaterialSlot>() == 4);
    assert!(core::mem::offset_of!(PbrMaterialSlot, base_color) == 0);
    assert!(core::mem::offset_of!(PbrMaterialSlot, emissive_strength) == 16);
    assert!(core::mem::offset_of!(PbrMaterialSlot, pbr_params) == 32);
    assert!(core::mem::offset_of!(PbrMaterialSlot, alpha_flags) == 48);
    assert!(core::mem::offset_of!(PbrMaterialSlot, extra_flags) == 64);
    assert!(core::mem::offset_of!(PbrMaterialSlot, clearcoat_params) == 80);
    assert!(core::mem::offset_of!(PbrMaterialSlot, clearcoat_tex_handles) == 96);
    assert!(core::mem::offset_of!(PbrMaterialSlot, clearcoat_tint_pad) == 112);
    assert!(core::mem::offset_of!(PbrMaterialSlot, sss_color_strength) == 128);
    assert!(core::mem::offset_of!(PbrMaterialSlot, sss_params) == 144);
    assert!(core::mem::offset_of!(PbrMaterialSlot, sss_tex_handles) == 160);
    assert!(core::mem::offset_of!(PbrMaterialSlot, anisotropy_params) == 176);
    assert!(core::mem::offset_of!(PbrMaterialSlot, anisotropy_tex_handles) == 192);
    assert!(core::mem::offset_of!(PbrMaterialSlot, anisotropy_reserved) == 208);
    assert!(core::mem::offset_of!(PbrMaterialSlot, transmission_ext) == 224);
    assert!(core::mem::offset_of!(PbrMaterialSlot, reserved_tail) == 240);
};

impl Default for PbrMaterialSlot {
    fn default() -> Self {
        Self::from_pbr_material(&PbrMaterial::default(), false, false, false, false)
    }
}

impl PbrMaterialSlot {
    /// 纯 CPU 构造并消毒 256B PBR 材质槽位（清洗 `NaN`/`±Inf` 与 `-0.0`）。
    ///
    /// - 前 80B 与既有 `MaterialUniform` 保持 100% 偏移和语义兼容；
    /// - 当未启用任何 Clearcoat / SSS / Anisotropy 扩展时，`(material_flags & 0x07) == 0`，
    ///   着色器可直接走零开销早退路径。
    #[must_use]
    pub fn from_pbr_material(
        mat: &PbrMaterial,
        has_base_color: bool,
        has_normal: bool,
        has_orm: bool,
        has_emissive: bool,
    ) -> Self {
        let alpha_cutoff = match mat.alpha_mode {
            AlphaMode::Mask { cutoff } => sanitize_unit(cutoff, 0.5),
            AlphaMode::Opaque | AlphaMode::Blend => -1.0,
        };

        let mut material_flags: u32 = MAT_FLAG_RECEIVE_DECALS;

        let (clearcoat_params, clearcoat_tex_handles, clearcoat_tint_pad) =
            if let Some(cc) = mat.clearcoat {
                let factor = cc.clamped_factor();
                if factor > 0.0 || cc.factor_texture.is_some() {
                    material_flags |= MAT_FLAG_CLEARCOAT;
                }
                let tint = cc.clamped_tint();
                (
                    [
                        factor,
                        cc.clamped_roughness(),
                        cc.clamped_ior(),
                        cc.clamped_normal_scale(),
                    ],
                    [
                        tex_handle_or_none(cc.factor_texture),
                        tex_handle_or_none(cc.roughness_texture),
                        tex_handle_or_none(cc.normal_texture),
                        cc.sampler_index.unwrap_or(MAT_TEX_HANDLE_NONE),
                    ],
                    [tint[0], tint[1], tint[2], 0.0],
                )
            } else {
                (
                    [0.0, 0.1, 1.5, 1.0],
                    [MAT_TEX_HANDLE_NONE; 4],
                    [1.0, 1.0, 1.0, 0.0],
                )
            };

        let (sss_color_strength, sss_params, sss_tex_handles) = if let Some(sss) = mat.subsurface {
            let strength = sss.clamped_strength();
            if strength > 0.0 {
                material_flags |= MAT_FLAG_SUBSURFACE;
            }
            let color = sss.clamped_scatter_color();
            (
                [color[0], color[1], color[2], strength],
                [
                    sss.clamped_thickness_scale(),
                    sss.clamped_distortion(),
                    sss.clamped_power(),
                    sss.clamped_ambient_scatter(),
                ],
                [
                    tex_handle_or_none(sss.thickness_texture),
                    tex_handle_or_none(sss.profile_lut_texture),
                    sss.sampler_index.unwrap_or(MAT_TEX_HANDLE_NONE),
                    sss.profile_id,
                ],
            )
        } else {
            (
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 0.35, 2.0, 0.0],
                [
                    MAT_TEX_HANDLE_NONE,
                    MAT_TEX_HANDLE_NONE,
                    MAT_TEX_HANDLE_NONE,
                    0,
                ],
            )
        };

        let (anisotropy_params, anisotropy_tex_handles) = if let Some(aniso) = mat.anisotropy {
            let strength = aniso.clamped_strength();
            if strength.abs() > 0.0 || aniso.anisotropy_texture.is_some() {
                material_flags |= MAT_FLAG_ANISOTROPY;
            }
            let (rot_cos, rot_sin) = aniso.rotation_cos_sin();
            (
                [strength, rot_cos, rot_sin, aniso.tangent_uv_channel as f32],
                [
                    tex_handle_or_none(aniso.anisotropy_texture),
                    tex_handle_or_none(aniso.direction_texture),
                    aniso.sampler_index.unwrap_or(MAT_TEX_HANDLE_NONE),
                    0,
                ],
            )
        } else {
            (
                [0.0, 1.0, 0.0, 0.0],
                [
                    MAT_TEX_HANDLE_NONE,
                    MAT_TEX_HANDLE_NONE,
                    MAT_TEX_HANDLE_NONE,
                    0,
                ],
            )
        };

        let transmission = mat.clamped_transmission();
        if transmission > 0.0 {
            material_flags |= MAT_FLAG_TRANSMISSION_INLINE;
        }

        Self {
            base_color: [
                sanitize_non_negative(mat.base_color[0], 1.0),
                sanitize_non_negative(mat.base_color[1], 1.0),
                sanitize_non_negative(mat.base_color[2], 1.0),
                sanitize_unit(mat.base_color[3], 1.0),
            ],
            emissive_strength: [
                sanitize_non_negative(mat.emissive[0], 0.0),
                sanitize_non_negative(mat.emissive[1], 0.0),
                sanitize_non_negative(mat.emissive[2], 0.0),
                sanitize_non_negative(mat.emissive_strength, 1.0),
            ],
            pbr_params: [
                canonicalize_zero(mat.clamped_metallic()),
                canonicalize_zero(mat.clamped_roughness()),
                sanitize_finite(mat.normal_scale, 1.0),
                sanitize_unit(mat.occlusion_strength, 1.0),
            ],
            alpha_flags: [
                alpha_cutoff,
                if has_base_color { 1.0 } else { 0.0 },
                if has_normal { 1.0 } else { 0.0 },
                if has_orm { 1.0 } else { 0.0 },
            ],
            extra_flags: [
                if has_emissive { 1.0 } else { 0.0 },
                f32::from_bits(material_flags),
                f32::from_bits(MAT_EXT_BLOCK_NONE),
                0.0,
            ],
            clearcoat_params,
            clearcoat_tex_handles,
            clearcoat_tint_pad,
            sss_color_strength,
            sss_params,
            sss_tex_handles,
            anisotropy_params,
            anisotropy_tex_handles,
            anisotropy_reserved: [0.0; 4],
            transmission_ext: [
                transmission,
                mat.clamped_ior(),
                mat.clamped_thickness(),
                0.0,
            ],
            reserved_tail: [0.0; 4],
        }
    }

    /// 读取编码在 `extra_flags[1]` 中的 `material_flags: u32` 位掩码。
    #[inline]
    #[must_use]
    pub const fn material_flags(&self) -> u32 {
        self.extra_flags[1].to_bits()
    }

    /// 读取编码在 `extra_flags[2]` 中的预留外链块索引（默认 [`MAT_EXT_BLOCK_NONE`]）。
    #[inline]
    #[must_use]
    pub const fn ext_block_index(&self) -> u32 {
        self.extra_flags[2].to_bits()
    }

    /// 判断是否启用任意高级 PBR 材质扩展（`(material_flags & 0x07) != 0`）。
    #[inline]
    #[must_use]
    pub const fn has_pbr_extensions(&self) -> bool {
        (self.material_flags() & MAT_FLAGS_PBR_EXT_MASK) != 0
    }

    /// 显式覆写 `MAT_FLAG_RECEIVE_DECALS` 标志位（角色/植被等可置为 `false`）。
    #[inline]
    #[must_use]
    pub const fn with_receive_decals(mut self, receive_decals: bool) -> Self {
        let mut flags = self.extra_flags[1].to_bits();
        if receive_decals {
            flags |= MAT_FLAG_RECEIVE_DECALS;
        } else {
            flags &= !MAT_FLAG_RECEIVE_DECALS;
        }
        self.extra_flags[1] = f32::from_bits(flags);
        self
    }
}

#[inline]
const fn tex_handle_or_none(slot: Option<TextureSlot>) -> u32 {
    match slot {
        Some(s) => s.texture_id,
        None => MAT_TEX_HANDLE_NONE,
    }
}

#[inline]
fn sanitize_unit(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        canonicalize_zero(v.clamp(0.0, 1.0))
    } else {
        fallback
    }
}

#[inline]
fn sanitize_non_negative(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        canonicalize_zero(v.max(0.0))
    } else {
        fallback
    }
}

#[inline]
fn sanitize_finite(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        canonicalize_zero(v)
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use core::mem::{align_of, offset_of, size_of};

    use unbound_3d_core::{
        AnisotropyExtension, ClearcoatExtension, PbrMaterial, SubsurfaceExtension, TextureSlot,
    };

    use super::{
        MAT_EXT_BLOCK_NONE, MAT_FLAG_ANISOTROPY, MAT_FLAG_CLEARCOAT, MAT_FLAG_RECEIVE_DECALS,
        MAT_FLAG_SUBSURFACE, MAT_FLAG_TRANSMISSION_INLINE, MAT_FLAGS_PBR_EXT_MASK,
        MAT_TEX_HANDLE_NONE, PbrMaterialSlot,
    };

    #[test]
    fn pbr_material_slot_layout_matches_frozen_256b_contract() {
        assert_eq!(size_of::<PbrMaterialSlot>(), 256);
        assert_eq!(size_of::<PbrMaterialSlot>() % 16, 0);
        assert_eq!(align_of::<PbrMaterialSlot>(), 4);
        assert_eq!(offset_of!(PbrMaterialSlot, base_color), 0);
        assert_eq!(offset_of!(PbrMaterialSlot, emissive_strength), 16);
        assert_eq!(offset_of!(PbrMaterialSlot, pbr_params), 32);
        assert_eq!(offset_of!(PbrMaterialSlot, alpha_flags), 48);
        assert_eq!(offset_of!(PbrMaterialSlot, extra_flags), 64);
        assert_eq!(offset_of!(PbrMaterialSlot, clearcoat_params), 80);
        assert_eq!(offset_of!(PbrMaterialSlot, clearcoat_tex_handles), 96);
        assert_eq!(offset_of!(PbrMaterialSlot, clearcoat_tint_pad), 112);
        assert_eq!(offset_of!(PbrMaterialSlot, sss_color_strength), 128);
        assert_eq!(offset_of!(PbrMaterialSlot, sss_params), 144);
        assert_eq!(offset_of!(PbrMaterialSlot, sss_tex_handles), 160);
        assert_eq!(offset_of!(PbrMaterialSlot, anisotropy_params), 176);
        assert_eq!(offset_of!(PbrMaterialSlot, anisotropy_tex_handles), 192);
        assert_eq!(offset_of!(PbrMaterialSlot, anisotropy_reserved), 208);
        assert_eq!(offset_of!(PbrMaterialSlot, transmission_ext), 224);
        assert_eq!(offset_of!(PbrMaterialSlot, reserved_tail), 240);
    }

    #[test]
    fn plain_pbr_material_sets_zero_extension_bits_and_preserves_early_out() {
        let mat = PbrMaterial::default()
            .with_base_color([0.4, 0.5, 0.6, 1.0])
            .with_metallic(0.2)
            .with_roughness(0.35);
        let slot = PbrMaterialSlot::from_pbr_material(&mat, true, false, true, false);
        assert_eq!(slot.material_flags() & MAT_FLAGS_PBR_EXT_MASK, 0);
        assert!(!slot.has_pbr_extensions());
        assert_ne!(slot.material_flags() & MAT_FLAG_RECEIVE_DECALS, 0);
        assert_eq!(slot.ext_block_index(), MAT_EXT_BLOCK_NONE);
        assert_eq!(slot.clearcoat_tex_handles, [MAT_TEX_HANDLE_NONE; 4]);
        assert_eq!(slot.alpha_flags, [-1.0, 1.0, 0.0, 1.0]);
        assert_eq!(slot.extra_flags[0], 0.0);

        let no_decal = slot.with_receive_decals(false);
        assert_eq!(no_decal.material_flags() & MAT_FLAG_RECEIVE_DECALS, 0);
    }

    #[test]
    fn extended_pbr_material_encodes_clearcoat_sss_anisotropy_and_transmission() {
        let mat = PbrMaterial::default()
            .with_transmission(0.8)
            .with_ior(1.52)
            .with_thickness(0.3)
            .with_clearcoat(
                ClearcoatExtension::new(0.9, 0.08)
                    .with_ior(1.6)
                    .with_normal_scale(0.75)
                    .with_tint([0.9, 0.95, 1.0])
                    .with_factor_texture(TextureSlot::linear(11))
                    .with_sampler_index(2),
            )
            .with_subsurface(
                SubsurfaceExtension::new([1.0, 0.3, 0.15], 0.65)
                    .with_thickness_scale(1.2)
                    .with_distortion(0.45)
                    .with_power(3.5)
                    .with_ambient_scatter(0.2)
                    .with_thickness_texture(TextureSlot::linear(12))
                    .with_profile_id(4),
            )
            .with_anisotropy(
                AnisotropyExtension::new(0.8, core::f32::consts::FRAC_PI_2)
                    .with_tangent_uv_channel(1)
                    .with_direction_texture(TextureSlot::linear(13))
                    .with_sampler_index(3),
            );

        let slot = PbrMaterialSlot::from_pbr_material(&mat, false, false, false, true);
        let flags = slot.material_flags();
        assert_ne!(flags & MAT_FLAG_CLEARCOAT, 0);
        assert_ne!(flags & MAT_FLAG_SUBSURFACE, 0);
        assert_ne!(flags & MAT_FLAG_ANISOTROPY, 0);
        assert_ne!(flags & MAT_FLAG_TRANSMISSION_INLINE, 0);
        assert!(slot.has_pbr_extensions());

        assert_eq!(slot.clearcoat_params, [0.9, 0.08, 1.6, 0.75]);
        assert_eq!(
            slot.clearcoat_tex_handles,
            [11, MAT_TEX_HANDLE_NONE, MAT_TEX_HANDLE_NONE, 2]
        );
        assert_eq!(slot.clearcoat_tint_pad, [0.9, 0.95, 1.0, 0.0]);

        assert_eq!(slot.sss_color_strength, [1.0, 0.3, 0.15, 0.65]);
        assert_eq!(slot.sss_params, [1.2, 0.45, 3.5, 0.2]);
        assert_eq!(
            slot.sss_tex_handles,
            [12, MAT_TEX_HANDLE_NONE, MAT_TEX_HANDLE_NONE, 4]
        );

        assert!((slot.anisotropy_params[0] - 0.8).abs() < 1e-6);
        assert!(slot.anisotropy_params[1].abs() < 1e-6);
        assert!((slot.anisotropy_params[2] - 1.0).abs() < 1e-6);
        assert_eq!(slot.anisotropy_params[3], 1.0);
        assert_eq!(slot.anisotropy_tex_handles, [MAT_TEX_HANDLE_NONE, 13, 3, 0]);
        assert_eq!(slot.transmission_ext, [0.8, 1.52, 0.3, 0.0]);
    }
}
