//! Metallic-Roughness PBR 材质模型、贴图色彩空间与 UV 寻址模式定义。

/// 纹理采样的色彩空间约定。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureColorSpace {
    /// sRGB 编码纹理（用于 `BaseColor` 与 `Emissive`）。
    Srgb,
    /// 线性空间纹理（用于切线空间 `Normal` 与统一 `ORM`）。
    Linear,
}

/// 纹理单轴 UV 寻址模式（支持独立的 U/V 寻址，含 `MirroredRepeat`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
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
#[derive(Debug, Clone, Copy, PartialEq, Default)]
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
}

/// 单张 PBR 纹理绑定槽位描述，携带逻辑纹理 ID、色彩空间与独立 U/V 寻址模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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
        if self.metallic.is_finite() {
            self.metallic.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::PbrMaterial;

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
}
