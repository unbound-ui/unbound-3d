//! 通用材质句柄（[`MaterialHandle`]）及 Metallic-Roughness PBR 材质模型、贴图色彩空间与 UV 寻址模式定义。

use core::fmt;

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::geometry::canonicalize_f32;

/// 指向全局材质 SSBO 中通用 `#[repr(C)]` 材质载荷与 Bindless 贴图编号的 `u32` 句柄。
///
/// 官方 [`PbrMaterial`] 与外部自定义风格化材质均通过该句柄平等传递数据，
/// 不包含任何 PBR 专属字段或底层 Vulkan 内部句柄。
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable, Serialize, Deserialize,
)]
pub struct MaterialHandle(pub u32);

impl Default for MaterialHandle {
    /// 默认返回 [`Self::INVALID`]，避免未赋值句柄静默引用槽位 0。
    #[inline]
    fn default() -> Self {
        Self::INVALID
    }
}

impl MaterialHandle {
    /// 无效/哨兵句柄（`u32::MAX`），表示尚未分配或绑定材质。
    pub const INVALID: Self = Self(u32::MAX);

    /// 槽位 0 句柄常量（供下游资源池在需要时约定为回退材质槽位）。
    pub const DEFAULT: Self = Self(0);

    /// 从原始 `u32` 句柄值构造。
    #[inline]
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// 返回底层 `u32` 句柄值。
    #[inline]
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// 判断当前句柄是否为有效句柄（不等于 [`Self::INVALID`]）。
    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.0 != Self::INVALID.0
    }
}

impl fmt::Display for MaterialHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_valid() {
            write!(f, "MaterialHandle({})", self.0)
        } else {
            f.write_str("MaterialHandle(INVALID)")
        }
    }
}

/// 纹理采样的色彩空间约定。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TextureColorSpace {
    /// sRGB 编码纹理（用于 `BaseColor` 与 `Emissive`）。
    Srgb,
    /// 线性空间纹理（用于切线空间 `Normal` 与统一 `ORM`）。
    Linear,
}

/// 纹理单轴 UV 寻址模式（支持独立的 U/V 寻址，含 `MirroredRepeat`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum WrapMode {
    /// 边缘钳制（`CLAMP_TO_EDGE`）。
    ClampToEdge,
    /// 平铺重复（`REPEAT`）。
    #[default]
    Repeat,
    /// 镜像重复（`MIRRORED_REPEAT`）。
    MirroredRepeat,
}

/// PBR 材质透明裁剪与混合模式。
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum AlphaMode {
    /// 完全不透明：写入深度并关闭颜色混合。
    #[default]
    Opaque,
    /// Alpha 裁剪：当片元 `alpha < cutoff` 时丢弃，写入深度并关闭颜色混合。
    Mask {
        /// 裁剪阈值，常规范围为 `[0.0, 1.0]`。
        cutoff: f32,
    },
    /// 半透明混合：关闭深度写入并按从远到近顺序混合绘制。
    Blend,
}

impl AlphaMode {
    /// 返回透明渲染排序阶段权重（`Opaque = 0`、`Mask = 1`、`Blend = 2`）。
    #[must_use]
    pub const fn sort_rank(self) -> u8 {
        match self {
            Self::Opaque => 0,
            Self::Mask { .. } => 1,
            Self::Blend => 2,
        }
    }

    /// 返回经 `[0.0, 1.0]` 钳制后的 `Mask` 裁剪阈值（非有限值回退至 `0.5`）；非 `Mask` 模式返回 `None`。
    #[must_use]
    pub fn clamped_cutoff(self) -> Option<f32> {
        match self {
            Self::Mask { cutoff } => Some(sanitize_unit(cutoff, 0.5)),
            Self::Opaque | Self::Blend => None,
        }
    }

    /// 返回裁剪阈值消毒后的透明模式。
    #[must_use]
    pub fn sanitized(self) -> Self {
        match self {
            Self::Mask { cutoff } => Self::Mask {
                cutoff: sanitize_unit(cutoff, 0.5),
            },
            Self::Opaque | Self::Blend => self,
        }
    }

    /// 校验透明模式参数是否有限且处于合法区间。
    #[must_use]
    pub fn is_valid(self) -> bool {
        match self {
            Self::Mask { cutoff } => cutoff.is_finite() && (0.0..=1.0).contains(&cutoff),
            Self::Opaque | Self::Blend => true,
        }
    }
}

/// 单张 PBR 纹理绑定槽位描述，携带逻辑纹理 ID、色彩空间与独立 U/V 寻址模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TextureSlot {
    /// 渲染内核或外部纹理表中的纹理槽位标识。
    pub texture_id: u32,
    /// 该槽位预期的采样色彩空间。
    pub color_space: TextureColorSpace,
    /// U 方向 UV 寻址模式。
    pub address_mode_u: WrapMode,
    /// V 方向 UV 寻址模式。
    pub address_mode_v: WrapMode,
}

impl TextureSlot {
    /// 创建 sRGB 色彩空间的纹理绑定槽位（默认 `Repeat`）。
    #[must_use]
    pub const fn srgb(texture_id: u32) -> Self {
        Self {
            texture_id,
            color_space: TextureColorSpace::Srgb,
            address_mode_u: WrapMode::Repeat,
            address_mode_v: WrapMode::Repeat,
        }
    }

    /// 创建线性色彩空间的纹理绑定槽位（默认 `Repeat`）。
    #[must_use]
    pub const fn linear(texture_id: u32) -> Self {
        Self {
            texture_id,
            color_space: TextureColorSpace::Linear,
            address_mode_u: WrapMode::Repeat,
            address_mode_v: WrapMode::Repeat,
        }
    }

    /// 独立设置 U 与 V 方向的 UV 寻址模式。
    #[must_use]
    pub const fn with_address_modes(mut self, u: WrapMode, v: WrapMode) -> Self {
        self.address_mode_u = u;
        self.address_mode_v = v;
        self
    }
}

/// 完整 Metallic-Roughness PBR 材质描述。
///
/// 贴图通道色彩空间约定：
/// - `base_color_texture` 与 `emissive_texture` 为 [`TextureColorSpace::Srgb`]；
/// - `normal_texture` 与 `orm_texture`（`R=AO, G=Roughness, B=Metallic`）为 [`TextureColorSpace::Linear`]。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PbrMaterial {
    /// 基础反照率乘子（RGBA）。
    pub base_color: [f32; 4],
    /// 金属度因子（`[0.0, 1.0]`）。
    pub metallic: f32,
    /// 粗糙度因子（`[0.04, 1.0]`）。
    pub roughness: f32,
    /// 自发光 RGB 因子。
    pub emissive: [f32; 3],
    /// 自发光强度倍率（`>= 0.0`）。
    pub emissive_strength: f32,
    /// 切线空间法线扰动缩放系数。
    pub normal_scale: f32,
    /// 环境遮蔽（AO）影响强度（`[0.0, 1.0]`）。
    pub occlusion_strength: f32,
    /// 透射/折射强度因子（`[0.0, 1.0]`，默认 `0.0` 表示非折射材质）。
    pub transmission: f32,
    /// 电介质折射率（Index of Refraction，合法范围 `[1.0, 3.0]`，默认 `1.5` 对应常规玻璃）。
    pub ior: f32,
    /// 折射介质等效厚度（世界单位，`>= 0.0`，默认 `0.0` 表示薄壁无偏移）。
    pub thickness: f32,
    /// 透明模式（`Opaque` / `Mask` / `Blend`）。
    pub alpha_mode: AlphaMode,
    /// 是否关闭背面剔除进行双面渲染。
    pub double_sided: bool,
    /// sRGB `BaseColor` 纹理槽位。
    pub base_color_texture: Option<TextureSlot>,
    /// 线性切线空间 `Normal` 纹理槽位。
    pub normal_texture: Option<TextureSlot>,
    /// 线性统一 `ORM` 纹理槽位（R=AO, G=Roughness, B=Metallic）。
    pub orm_texture: Option<TextureSlot>,
    /// sRGB `Emissive` 纹理槽位。
    pub emissive_texture: Option<TextureSlot>,
}

impl Default for PbrMaterial {
    fn default() -> Self {
        Self {
            base_color: [1.0, 1.0, 1.0, 1.0],
            metallic: 0.0,
            roughness: 0.5,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 1.0,
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            transmission: 0.0,
            ior: 1.5,
            thickness: 0.0,
            alpha_mode: AlphaMode::Opaque,
            double_sided: false,
            base_color_texture: None,
            normal_texture: None,
            orm_texture: None,
            emissive_texture: None,
        }
    }
}

impl PbrMaterial {
    /// 设置基础反照率 RGBA 因子。
    #[must_use]
    pub const fn with_base_color(mut self, base_color: [f32; 4]) -> Self {
        self.base_color = base_color;
        self
    }

    /// 设置金属度因子。
    #[must_use]
    pub const fn with_metallic(mut self, metallic: f32) -> Self {
        self.metallic = metallic;
        self
    }

    /// 设置粗糙度因子。
    #[must_use]
    pub const fn with_roughness(mut self, roughness: f32) -> Self {
        self.roughness = roughness;
        self
    }

    /// 设置自发光 RGB 因子与强度倍率。
    #[must_use]
    pub const fn with_emissive(mut self, emissive: [f32; 3], strength: f32) -> Self {
        self.emissive = emissive;
        self.emissive_strength = strength;
        self
    }

    /// 设置切线空间法线缩放系数。
    #[must_use]
    pub const fn with_normal_scale(mut self, normal_scale: f32) -> Self {
        self.normal_scale = normal_scale;
        self
    }

    /// 设置环境遮蔽（AO）强度。
    #[must_use]
    pub const fn with_occlusion_strength(mut self, occlusion_strength: f32) -> Self {
        self.occlusion_strength = occlusion_strength;
        self
    }

    /// 设置透射/折射强度因子（`[0.0, 1.0]`）。
    #[must_use]
    pub const fn with_transmission(mut self, transmission: f32) -> Self {
        self.transmission = transmission;
        self
    }

    /// 设置电介质折射率（IOR，默认 `1.5`）。
    #[must_use]
    pub const fn with_ior(mut self, ior: f32) -> Self {
        self.ior = ior;
        self
    }

    /// 设置折射介质等效厚度（世界单位，`>= 0.0`）。
    #[must_use]
    pub const fn with_thickness(mut self, thickness: f32) -> Self {
        self.thickness = thickness;
        self
    }

    /// 设置透明模式（`Opaque` / `Mask` / `Blend`）。
    #[must_use]
    pub const fn with_alpha_mode(mut self, alpha_mode: AlphaMode) -> Self {
        self.alpha_mode = alpha_mode;
        self
    }

    /// 设置是否双面渲染。
    #[must_use]
    pub const fn with_double_sided(mut self, double_sided: bool) -> Self {
        self.double_sided = double_sided;
        self
    }

    /// 绑定 `BaseColor` 纹理（自动规范为 [`TextureColorSpace::Srgb`]）。
    #[must_use]
    pub const fn with_base_color_texture(mut self, mut slot: TextureSlot) -> Self {
        slot.color_space = TextureColorSpace::Srgb;
        self.base_color_texture = Some(slot);
        self
    }

    /// 绑定切线空间 `Normal` 纹理（自动规范为 [`TextureColorSpace::Linear`]）。
    #[must_use]
    pub const fn with_normal_texture(mut self, mut slot: TextureSlot) -> Self {
        slot.color_space = TextureColorSpace::Linear;
        self.normal_texture = Some(slot);
        self
    }

    /// 绑定统一 `ORM` 纹理（自动规范为 [`TextureColorSpace::Linear`]）。
    #[must_use]
    pub const fn with_orm_texture(mut self, mut slot: TextureSlot) -> Self {
        slot.color_space = TextureColorSpace::Linear;
        self.orm_texture = Some(slot);
        self
    }

    /// 绑定 `Emissive` 纹理（自动规范为 [`TextureColorSpace::Srgb`]）。
    #[must_use]
    pub const fn with_emissive_texture(mut self, mut slot: TextureSlot) -> Self {
        slot.color_space = TextureColorSpace::Srgb;
        self.emissive_texture = Some(slot);
        self
    }

    /// 返回经微表面下限钳制后的有效粗糙度（`[0.04, 1.0]`，非有限值回退至默认值 `0.5`）。
    #[must_use]
    pub fn clamped_roughness(&self) -> f32 {
        if self.roughness.is_finite() {
            self.roughness.clamp(0.04, 1.0)
        } else {
            0.5
        }
    }

    /// 返回钳制至 `[0.0, 1.0]` 的有效金属度（非有限值回退至默认值 `0.0`）。
    #[must_use]
    pub fn clamped_metallic(&self) -> f32 {
        sanitize_unit(self.metallic, 0.0)
    }

    /// 返回钳制至 `[0.0, 1.0]` 的有效透明度分量（`base_color[3]`，非有限值回退至 `1.0`）。
    #[must_use]
    pub fn clamped_alpha(&self) -> f32 {
        sanitize_unit(self.base_color[3], 1.0)
    }

    /// 返回消毒后的基础反照率 RGBA（RGB 钳制为非负有限值、非有限回退 `1.0`，Alpha 钳制至 `[0.0, 1.0]`）。
    #[must_use]
    pub fn clamped_base_color(&self) -> [f32; 4] {
        [
            sanitize_non_negative(self.base_color[0], 1.0),
            sanitize_non_negative(self.base_color[1], 1.0),
            sanitize_non_negative(self.base_color[2], 1.0),
            self.clamped_alpha(),
        ]
    }

    /// 返回消毒后的自发光 RGB 因子（非负有限值，非有限值回退 `0.0`）。
    #[must_use]
    pub fn clamped_emissive(&self) -> [f32; 3] {
        [
            sanitize_non_negative(self.emissive[0], 0.0),
            sanitize_non_negative(self.emissive[1], 0.0),
            sanitize_non_negative(self.emissive[2], 0.0),
        ]
    }

    /// 返回消毒后的自发光强度倍率（非负有限值，非有限值回退 `1.0`）。
    #[must_use]
    pub fn clamped_emissive_strength(&self) -> f32 {
        sanitize_non_negative(self.emissive_strength, 1.0)
    }

    /// 返回消毒后的切线空间法线缩放系数（非有限值回退 `1.0`）。
    #[must_use]
    pub fn clamped_normal_scale(&self) -> f32 {
        sanitize_finite(self.normal_scale, 1.0)
    }

    /// 返回钳制至 `[0.0, 1.0]` 的环境遮蔽（AO）强度（非有限值回退 `1.0`）。
    #[must_use]
    pub fn clamped_occlusion_strength(&self) -> f32 {
        sanitize_unit(self.occlusion_strength, 1.0)
    }

    /// 返回钳制至 `[0.0, 1.0]` 的透射/折射强度（非有限值回退 `0.0`）。
    #[must_use]
    pub fn clamped_transmission(&self) -> f32 {
        sanitize_unit(self.transmission, 0.0)
    }

    /// 返回钳制至 `[1.0, 3.0]` 的电介质折射率（非有限值回退 `1.5`）。
    #[must_use]
    pub fn clamped_ior(&self) -> f32 {
        if self.ior.is_finite() {
            canonicalize_f32(self.ior.clamp(1.0, 3.0))
        } else {
            1.5
        }
    }

    /// 返回消毒后的折射介质等效厚度（非负有限值，非有限值回退 `0.0`）。
    #[must_use]
    pub fn clamped_thickness(&self) -> f32 {
        sanitize_non_negative(self.thickness, 0.0)
    }

    /// 校验全部标量、颜色与透明模式参数是否有限且位于物理合法区间。
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.base_color[0].is_finite()
            && self.base_color[0] >= 0.0
            && self.base_color[1].is_finite()
            && self.base_color[1] >= 0.0
            && self.base_color[2].is_finite()
            && self.base_color[2] >= 0.0
            && self.base_color[3].is_finite()
            && (0.0..=1.0).contains(&self.base_color[3])
            && self.metallic.is_finite()
            && (0.0..=1.0).contains(&self.metallic)
            && self.roughness.is_finite()
            && (0.04..=1.0).contains(&self.roughness)
            && self.emissive.iter().all(|c| c.is_finite() && *c >= 0.0)
            && self.emissive_strength.is_finite()
            && self.emissive_strength >= 0.0
            && self.normal_scale.is_finite()
            && self.occlusion_strength.is_finite()
            && (0.0..=1.0).contains(&self.occlusion_strength)
            && self.transmission.is_finite()
            && (0.0..=1.0).contains(&self.transmission)
            && self.ior.is_finite()
            && (1.0..=3.0).contains(&self.ior)
            && self.thickness.is_finite()
            && self.thickness >= 0.0
            && self.alpha_mode.is_valid()
    }

    /// 确定性消毒全部材质标量、颜色、透明模式与贴图色彩空间约定。
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            base_color: self.clamped_base_color(),
            metallic: self.clamped_metallic(),
            roughness: self.clamped_roughness(),
            emissive: self.clamped_emissive(),
            emissive_strength: self.clamped_emissive_strength(),
            normal_scale: self.clamped_normal_scale(),
            occlusion_strength: self.clamped_occlusion_strength(),
            transmission: self.clamped_transmission(),
            ior: self.clamped_ior(),
            thickness: self.clamped_thickness(),
            alpha_mode: self.alpha_mode.sanitized(),
            double_sided: self.double_sided,
            base_color_texture: self.base_color_texture.map(|mut slot| {
                slot.color_space = TextureColorSpace::Srgb;
                slot
            }),
            normal_texture: self.normal_texture.map(|mut slot| {
                slot.color_space = TextureColorSpace::Linear;
                slot
            }),
            orm_texture: self.orm_texture.map(|mut slot| {
                slot.color_space = TextureColorSpace::Linear;
                slot
            }),
            emissive_texture: self.emissive_texture.map(|mut slot| {
                slot.color_space = TextureColorSpace::Srgb;
                slot
            }),
        }
    }
}

#[inline]
fn sanitize_unit(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        canonicalize_f32(v.clamp(0.0, 1.0))
    } else {
        fallback
    }
}

#[inline]
fn sanitize_non_negative(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        canonicalize_f32(v.max(0.0))
    } else {
        fallback
    }
}

#[inline]
fn sanitize_finite(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        canonicalize_f32(v)
    } else {
        fallback
    }
}

/// 将单个线性色彩通道转换为 sRGB（IEC 61966-2-1）。
#[must_use]
pub fn linear_channel_to_srgb(channel: f32) -> f32 {
    if !channel.is_finite() {
        return 0.0;
    }
    let c = channel.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// 将线性 RGB 颜色数组转换为 sRGB（适配 `pbr.frag.slang` 顶点色解码）。
#[must_use]
pub fn linear_to_srgb(linear: [f32; 3]) -> [f32; 3] {
    [
        linear_channel_to_srgb(linear[0]),
        linear_channel_to_srgb(linear[1]),
        linear_channel_to_srgb(linear[2]),
    ]
}

/// 清洗并钳制线性 RGB 颜色，避免 NaN/Inf 或越界负值进入顶点缓冲。
#[must_use]
pub fn sanitize_linear_color(color: [f32; 3]) -> [f32; 3] {
    [
        if color[0].is_finite() {
            color[0].clamp(0.0, 1.0)
        } else {
            0.0
        },
        if color[1].is_finite() {
            color[1].clamp(0.0, 1.0)
        } else {
            0.0
        },
        if color[2].is_finite() {
            color[2].clamp(0.0, 1.0)
        } else {
            0.0
        },
    ]
}

#[cfg(test)]
mod tests {
    use core::mem::{align_of, size_of};

    use bytemuck::{Pod, Zeroable};

    use super::{AlphaMode, MaterialHandle, PbrMaterial, TextureColorSpace, TextureSlot};
    use crate::render_layer::RenderLayerMask;

    #[test]
    fn material_handle_constants_validity_pod_and_display_are_consistent() {
        assert_eq!(MaterialHandle::new(0), MaterialHandle::DEFAULT);
        assert_eq!(MaterialHandle::new(u32::MAX), MaterialHandle::INVALID);
        assert_eq!(MaterialHandle::default(), MaterialHandle::INVALID);
        assert_eq!(MaterialHandle::new(42).raw(), 42);

        assert!(MaterialHandle::DEFAULT.is_valid());
        assert!(MaterialHandle::new(42).is_valid());
        assert!(MaterialHandle::new(u32::MAX - 1).is_valid());
        assert!(!MaterialHandle::INVALID.is_valid());

        assert_eq!(size_of::<MaterialHandle>(), 4);
        assert_eq!(align_of::<MaterialHandle>(), 4);
        assert_eq!(MaterialHandle::zeroed(), MaterialHandle::new(0));

        #[repr(C)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
        struct TestGpuHeader {
            layer: RenderLayerMask,
            material: MaterialHandle,
            pad: u32,
        }

        assert_eq!(size_of::<TestGpuHeader>(), 16);
        let header = TestGpuHeader {
            layer: RenderLayerMask::layer(3),
            material: MaterialHandle::new(7),
            pad: 0,
        };
        let bytes = bytemuck::bytes_of(&header);
        assert_eq!(bytes.len(), 16);
        let decoded: &TestGpuHeader = bytemuck::from_bytes(bytes);
        assert_eq!(*decoded, header);

        assert_eq!(MaterialHandle::new(7).to_string(), "MaterialHandle(7)");
        assert_eq!(
            MaterialHandle::INVALID.to_string(),
            "MaterialHandle(INVALID)"
        );
    }

    #[test]
    fn clamped_roughness_and_metallic_sanitize_nan_and_inf() {
        let nan_mat = PbrMaterial::default()
            .with_roughness(f32::NAN)
            .with_metallic(f32::NAN);
        assert_eq!(nan_mat.clamped_roughness(), 0.5);
        assert_eq!(nan_mat.clamped_metallic(), 0.0);

        let inf_mat = PbrMaterial::default()
            .with_roughness(f32::INFINITY)
            .with_metallic(f32::NEG_INFINITY);
        assert_eq!(inf_mat.clamped_roughness(), 0.5);
        assert_eq!(inf_mat.clamped_metallic(), 0.0);

        let valid_mat = PbrMaterial::default()
            .with_roughness(0.01)
            .with_metallic(1.5);
        assert_eq!(valid_mat.clamped_roughness(), 0.04);
        assert_eq!(valid_mat.clamped_metallic(), 1.0);
    }

    #[test]
    fn material_sanitized_clamps_all_scalars_colors_alpha_and_is_bit_deterministic() {
        let dirty = PbrMaterial {
            base_color: [-0.5, f32::NAN, f32::INFINITY, 2.5],
            metallic: -0.0,
            roughness: f32::NEG_INFINITY,
            emissive: [-1.0, f32::NAN, f32::INFINITY],
            emissive_strength: f32::NAN,
            normal_scale: f32::INFINITY,
            occlusion_strength: -0.25,
            transmission: f32::NAN,
            ior: 0.2,
            thickness: -3.0,
            alpha_mode: AlphaMode::Mask { cutoff: f32::NAN },
            double_sided: true,
            base_color_texture: Some(TextureSlot::linear(1)),
            normal_texture: Some(TextureSlot::srgb(2)),
            orm_texture: Some(TextureSlot::srgb(3)),
            emissive_texture: Some(TextureSlot::linear(4)),
        };
        assert!(!dirty.is_valid());
        assert!(!dirty.alpha_mode.is_valid());
        assert_eq!(dirty.alpha_mode.clamped_cutoff(), Some(0.5));

        let a = dirty.sanitized();
        let b = dirty.sanitized();
        assert!(a.is_valid());
        assert_eq!(a, b);
        assert_eq!(a.base_color, [0.0, 1.0, 1.0, 1.0]);
        assert_eq!(a.metallic.to_bits(), 0.0_f32.to_bits());
        assert_eq!(a.roughness, 0.5);
        assert_eq!(a.emissive, [0.0, 0.0, 0.0]);
        assert_eq!(a.emissive_strength, 1.0);
        assert_eq!(a.normal_scale, 1.0);
        assert_eq!(a.occlusion_strength, 0.0);
        assert_eq!(a.transmission, 0.0);
        assert_eq!(a.ior, 1.0);
        assert_eq!(a.thickness.to_bits(), 0.0_f32.to_bits());
        assert_eq!(a.alpha_mode, AlphaMode::Mask { cutoff: 0.5 });
        assert_eq!(
            a.base_color_texture.expect("bc").color_space,
            TextureColorSpace::Srgb
        );
        assert_eq!(
            a.normal_texture.expect("nm").color_space,
            TextureColorSpace::Linear
        );
        assert_eq!(
            a.orm_texture.expect("orm").color_space,
            TextureColorSpace::Linear
        );
        assert_eq!(
            a.emissive_texture.expect("em").color_space,
            TextureColorSpace::Srgb
        );

        // 逐比特校验关键标量确定性与幂等性。
        let c = a.sanitized();
        for axis in 0..4 {
            assert_eq!(a.base_color[axis].to_bits(), c.base_color[axis].to_bits());
        }
        assert_eq!(a.metallic.to_bits(), c.metallic.to_bits());
        assert_eq!(a.roughness.to_bits(), c.roughness.to_bits());
        assert_eq!(
            a.occlusion_strength.to_bits(),
            c.occlusion_strength.to_bits()
        );
        assert_eq!(a.alpha_mode.clamped_cutoff(), Some(0.5));
        assert_eq!(AlphaMode::Opaque.clamped_cutoff(), None);
        assert_eq!(AlphaMode::Blend.clamped_cutoff(), None);
        assert_eq!(
            AlphaMode::Mask { cutoff: -1.0 }.sanitized(),
            AlphaMode::Mask { cutoff: 0.0 }
        );
        assert_eq!(
            AlphaMode::Mask { cutoff: 3.0 }.sanitized(),
            AlphaMode::Mask { cutoff: 1.0 }
        );
    }

    #[test]
    fn pbr_material_refraction_fields_sanitize_and_deserialize_backward_compatibly() {
        let def = PbrMaterial::default();
        assert_eq!(def.transmission, 0.0);
        assert_eq!(def.ior, 1.5);
        assert_eq!(def.thickness, 0.0);
        assert!(def.is_valid());

        let glass = PbrMaterial::default()
            .with_transmission(0.9)
            .with_ior(1.52)
            .with_thickness(0.25);
        assert!(glass.is_valid());
        assert_eq!(glass.clamped_transmission(), 0.9);
        assert_eq!(glass.clamped_ior(), 1.52);
        assert_eq!(glass.clamped_thickness(), 0.25);

        let dirty = PbrMaterial::default()
            .with_transmission(2.0)
            .with_ior(f32::NAN)
            .with_thickness(f32::INFINITY);
        assert!(!dirty.is_valid());
        assert_eq!(dirty.clamped_transmission(), 1.0);
        assert_eq!(dirty.clamped_ior(), 1.5);
        assert_eq!(dirty.clamped_thickness(), 0.0);

        // 省略 R2 新增折射字段的旧版 JSON 必须无缝反序列化并回落默认值。
        let legacy_json = r#"{"base_color":[0.2,0.4,0.6,1.0],"metallic":0.5,"roughness":0.3}"#;
        let decoded: PbrMaterial = serde_json::from_str(legacy_json).expect("legacy json");
        assert_eq!(decoded.base_color, [0.2, 0.4, 0.6, 1.0]);
        assert_eq!(decoded.metallic, 0.5);
        assert_eq!(decoded.roughness, 0.3);
        assert_eq!(decoded.transmission, 0.0);
        assert_eq!(decoded.ior, 1.5);
        assert_eq!(decoded.thickness, 0.0);
    }
}
