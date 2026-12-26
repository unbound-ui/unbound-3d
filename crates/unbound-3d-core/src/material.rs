//! 通用材质句柄（[`MaterialHandle`]）、材质着色标记（[`SurfaceShadingFlags`]）、
//! 受光权重（[`MaterialReceptionWeights`]）、卡通材质（[`ToonMaterial`]）及 Metallic-Roughness PBR 材质模型定义。

use core::fmt;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign};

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

/// 材质级受光与风格化特性位掩码（零扩展 96B `GpuInstanceData`，由材质 Uniform 承载）。
///
/// 与 CPU/场景级 64 位 [`crate::RenderLayerMask`] 正交分工：
/// - `RenderLayerMask` 负责 Pass 级几何路由与分桶；
/// - `SurfaceShadingFlags` 与 [`MaterialReceptionWeights`] 负责单材质对共享 CSM、GTAO、雾效、IBL、局部光源与描边的参与控制。
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable, Serialize, Deserialize,
)]
pub struct SurfaceShadingFlags(pub u32);

impl SurfaceShadingFlags {
    /// 空标记：关闭全部可选环境与阴影接收。
    pub const EMPTY: Self = Self(0);
    /// 接收共享方向光 CSM 阴影。
    pub const RECEIVE_SHADOWS: Self = Self(1 << 0);
    /// 接收共享屏幕空间 GTAO 环境遮蔽。
    pub const RECEIVE_AO: Self = Self(1 << 1);
    /// 接收共享高度雾与大气散射。
    pub const RECEIVE_FOG: Self = Self(1 << 2);
    /// 接收基于图像的环境光照（IBL）。
    pub const RECEIVE_IBL: Self = Self(1 << 3);
    /// 接收场景局部光源（点光源与聚光灯）。
    pub const RECEIVE_LOCAL_LIGHTS: Self = Self(1 << 4);
    /// 允许参与反面外扩描边 Pass。
    pub const CAST_OUTLINE: Self = Self(1 << 5);

    /// 写实 PBR 材质默认标记：接收阴影、AO、雾效、IBL 与局部光源。
    pub const DEFAULT_PBR: Self = Self(
        Self::RECEIVE_SHADOWS.0
            | Self::RECEIVE_AO.0
            | Self::RECEIVE_FOG.0
            | Self::RECEIVE_IBL.0
            | Self::RECEIVE_LOCAL_LIGHTS.0,
    );

    /// 卡通 Toon 材质默认标记：接收阴影、AO、雾效、局部光源并启用描边。
    pub const DEFAULT_TOON: Self = Self(
        Self::RECEIVE_SHADOWS.0
            | Self::RECEIVE_AO.0
            | Self::RECEIVE_FOG.0
            | Self::RECEIVE_LOCAL_LIGHTS.0
            | Self::CAST_OUTLINE.0,
    );

    /// 全部已知标记位的并集。
    pub const ALL: Self = Self(Self::DEFAULT_PBR.0 | Self::CAST_OUTLINE.0);

    /// 从原始 `u32` 位掩码构造（仅保留已知有效位）。
    #[inline]
    #[must_use]
    pub const fn from_bits_truncate(bits: u32) -> Self {
        Self(bits & Self::ALL.0)
    }

    /// 返回底层 `u32` 位掩码。
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// 判断是否为空标记。
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// 判断是否完整包含 `other` 的全部标记位。
    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// 判断是否与 `other` 存在任意交集。
    #[inline]
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// 启用指定标记位并返回新掩码。
    #[inline]
    #[must_use]
    pub const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// 清除指定标记位并返回新掩码。
    #[inline]
    #[must_use]
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// 清除未知保留位，返回确定性消毒后的标记掩码。
    #[inline]
    #[must_use]
    pub const fn sanitized(self) -> Self {
        Self::from_bits_truncate(self.0)
    }
}

impl Default for SurfaceShadingFlags {
    /// 默认返回 [`Self::DEFAULT_PBR`]，保持写实 PBR 全量接收语义。
    #[inline]
    fn default() -> Self {
        Self::DEFAULT_PBR
    }
}

impl BitOr for SurfaceShadingFlags {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for SurfaceShadingFlags {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for SurfaceShadingFlags {
    type Output = Self;

    #[inline]
    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for SurfaceShadingFlags {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

/// 单材质对共享阴影、环境遮蔽（AO）与雾效的接收权重（范围 `[0.0, 1.0]`）。
///
/// 典型同屏混搭用法：
/// - 写实 PBR 场景：[`Self::FULL`]（`shadow = 1.0, ao = 1.0, fog = 1.0`）；
/// - 卡通角色脸部：[`Self::TOON_FACE`]（`shadow = 0.0, ao = 0.0, fog = 1.0`）保持通透洁净；
/// - 卡通角色服饰/头发：[`Self::TOON_CLOTH`]（`shadow = 0.7, ao = 0.25, fog = 1.0`）保留接触层次。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
#[serde(default)]
pub struct MaterialReceptionWeights {
    /// 共享 CSM 阴影接收权重（`[0.0, 1.0]`，`0.0` 表示完全不受外部阴影压暗）。
    pub shadow: f32,
    /// 共享 GTAO 环境遮蔽接收权重（`[0.0, 1.0]`，`0.0` 表示完全忽略 AO 暗角）。
    pub ao: f32,
    /// 共享高度雾/大气雾接收权重（`[0.0, 1.0]`，`0.0` 表示完全免疫雾效）。
    pub fog: f32,
}

impl MaterialReceptionWeights {
    /// 全量接收共享阴影、AO 与雾效（`1.0, 1.0, 1.0`）。
    pub const FULL: Self = Self {
        shadow: 1.0,
        ao: 1.0,
        fog: 1.0,
    };

    /// 完全关闭共享阴影、AO 与雾效接收（`0.0, 0.0, 0.0`）。
    pub const NONE: Self = Self {
        shadow: 0.0,
        ao: 0.0,
        fog: 0.0,
    };

    /// 卡通角色脸部预设：免疫阴影与 AO 脏斑，保留环境雾融入（`0.0, 0.0, 1.0`）。
    pub const TOON_FACE: Self = Self {
        shadow: 0.0,
        ao: 0.0,
        fog: 1.0,
    };

    /// 卡通角色服饰/头发预设：适度接收阴影与轻微 AO 层次（`0.7, 0.25, 1.0`）。
    pub const TOON_CLOTH: Self = Self {
        shadow: 0.7,
        ao: 0.25,
        fog: 1.0,
    };

    /// 显式构造材质接收权重。
    #[inline]
    #[must_use]
    pub const fn new(shadow: f32, ao: f32, fog: f32) -> Self {
        Self { shadow, ao, fog }
    }

    /// 设置阴影接收权重。
    #[inline]
    #[must_use]
    pub const fn with_shadow(mut self, shadow: f32) -> Self {
        self.shadow = shadow;
        self
    }

    /// 设置环境遮蔽（AO）接收权重。
    #[inline]
    #[must_use]
    pub const fn with_ao(mut self, ao: f32) -> Self {
        self.ao = ao;
        self
    }

    /// 设置雾效接收权重。
    #[inline]
    #[must_use]
    pub const fn with_fog(mut self, fog: f32) -> Self {
        self.fog = fog;
        self
    }

    /// 返回钳制至 `[0.0, 1.0]` 的阴影接收权重（非有限值回退至 `1.0`）。
    #[inline]
    #[must_use]
    pub fn clamped_shadow(&self) -> f32 {
        sanitize_unit(self.shadow, 1.0)
    }

    /// 返回钳制至 `[0.0, 1.0]` 的 AO 接收权重（非有限值回退至 `1.0`）。
    #[inline]
    #[must_use]
    pub fn clamped_ao(&self) -> f32 {
        sanitize_unit(self.ao, 1.0)
    }

    /// 返回钳制至 `[0.0, 1.0]` 的雾效接收权重（非有限值回退至 `1.0`）。
    #[inline]
    #[must_use]
    pub fn clamped_fog(&self) -> f32 {
        sanitize_unit(self.fog, 1.0)
    }

    /// 校验全部权重是否有限且位于 `[0.0, 1.0]` 区间。
    #[inline]
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.shadow.is_finite()
            && (0.0..=1.0).contains(&self.shadow)
            && self.ao.is_finite()
            && (0.0..=1.0).contains(&self.ao)
            && self.fog.is_finite()
            && (0.0..=1.0).contains(&self.fog)
    }

    /// 返回全部权重经 `[0.0, 1.0]` 钳制且消除 `-0.0` 后的确定性副本。
    #[inline]
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            shadow: self.clamped_shadow(),
            ao: self.clamped_ao(),
            fog: self.clamped_fog(),
        }
    }

    /// 结合 [`SurfaceShadingFlags`] 计算生效权重（关闭对应接收位时自动归零）。
    #[inline]
    #[must_use]
    pub fn effective_with_flags(self, flags: SurfaceShadingFlags) -> Self {
        let s = self.sanitized();
        Self {
            shadow: if flags.contains(SurfaceShadingFlags::RECEIVE_SHADOWS) {
                s.shadow
            } else {
                0.0
            },
            ao: if flags.contains(SurfaceShadingFlags::RECEIVE_AO) {
                s.ao
            } else {
                0.0
            },
            fog: if flags.contains(SurfaceShadingFlags::RECEIVE_FOG) {
                s.fog
            } else {
                0.0
            },
        }
    }

    /// 打包为与 Slang `float4 reception_weights` 对齐的 `[shadow, ao, fog, flags_bits_as_f32]` 向量。
    #[inline]
    #[must_use]
    pub fn pack_gpu_vec4(self, flags: SurfaceShadingFlags) -> [f32; 4] {
        let eff = self.effective_with_flags(flags);
        [
            eff.shadow,
            eff.ao,
            eff.fog,
            f32::from_bits(flags.sanitized().bits()),
        ]
    }
}

impl Default for MaterialReceptionWeights {
    #[inline]
    fn default() -> Self {
        Self::FULL
    }
}

/// 风格化卡通（Toon / Cel Shading）材质描述。
///
/// 支持多段 Cel Ramp、阶梯高光、视角边缘光、反面外扩描边及独立 [`SurfaceShadingFlags`] /
/// [`MaterialReceptionWeights`] 调制，直接对接共享无绑定 `unbound/toon_shading.slang` 模块。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToonMaterial {
    /// 基础反照率乘子（线性 RGBA）。
    pub base_color: [f32; 4],
    /// 暗部阴影染色乘子（线性 RGB，默认偏冷色避免暗部发灰）。
    pub shadow_tint: [f32; 3],
    /// Cel Ramp 色阶分段数（合法范围 `[2, 8]`，默认 `2`）。
    pub cel_bands: u32,
    /// 主色阶明暗交界阈值（`[0.0, 1.0]`，默认 `0.5`）。
    pub cel_threshold: f32,
    /// 色阶交界抗锯齿过渡平滑宽度（`[0.0, 1.0]`，默认 `0.04`）。
    pub cel_smoothness: f32,
    /// 阶梯高光线性颜色（RGB）。
    pub specular_color: [f32; 3],
    /// 阶梯高光光斑覆盖尺寸（`[0.0, 1.0]`，默认 `0.15`）。
    pub specular_size: f32,
    /// 阶梯高光边缘平滑宽度（`[0.0, 1.0]`，默认 `0.02`）。
    pub specular_smoothness: f32,
    /// 阶梯高光强度倍率（`>= 0.0`，默认 `0.35`）。
    pub specular_intensity: f32,
    /// 视角边缘光（Rim Light）线性颜色（RGB）。
    pub rim_color: [f32; 3],
    /// 边缘光 Fresnel 幂次（`[0.1, 64.0]`，默认 `3.0`）。
    pub rim_power: f32,
    /// 边缘光阶梯阈值（`[0.0, 1.0]`，默认 `0.5`）。
    pub rim_threshold: f32,
    /// 边缘光阶梯边缘平滑宽度（`[0.0, 1.0]`，默认 `0.08`）。
    pub rim_smoothness: f32,
    /// 边缘光强度倍率（`>= 0.0`，默认 `0.4`）。
    pub rim_intensity: f32,
    /// 反面外扩描边颜色（线性 RGBA）。
    pub outline_color: [f32; 4],
    /// 反面外扩描边基础宽度（世界单位，`>= 0.0`，默认 `0.015`）。
    pub outline_width: f32,
    /// 描边视距自适应缩放下界（世界单位，`>= 0.0`，默认 `0.5`）。
    pub outline_min_distance: f32,
    /// 描边视距自适应缩放上界（世界单位，`>= outline_min_distance`，默认 `25.0`）。
    pub outline_max_distance: f32,
    /// 材质级受光与特性位掩码（默认 [`SurfaceShadingFlags::DEFAULT_TOON`]）。
    pub shading_flags: SurfaceShadingFlags,
    /// 材质级共享阴影/AO/雾效接收权重（默认 [`MaterialReceptionWeights::FULL`]）。
    pub reception_weights: MaterialReceptionWeights,
    /// 透明裁剪与混合模式（默认 [`AlphaMode::Opaque`]）。
    pub alpha_mode: AlphaMode,
    /// 是否关闭背面剔除进行双面渲染。
    pub double_sided: bool,
    /// sRGB `BaseColor` 纹理槽位。
    pub base_color_texture: Option<TextureSlot>,
    /// sRGB Cel Ramp 查找表纹理槽位（可选，未绑定时由数学多段 Ramp 计算）。
    pub ramp_texture: Option<TextureSlot>,
    /// 线性切线空间 `Normal` 纹理槽位。
    pub normal_texture: Option<TextureSlot>,
}

impl Default for ToonMaterial {
    fn default() -> Self {
        Self {
            base_color: [1.0, 1.0, 1.0, 1.0],
            shadow_tint: [0.55, 0.52, 0.65],
            cel_bands: 2,
            cel_threshold: 0.5,
            cel_smoothness: 0.04,
            specular_color: [1.0, 1.0, 1.0],
            specular_size: 0.15,
            specular_smoothness: 0.02,
            specular_intensity: 0.35,
            rim_color: [1.0, 1.0, 1.0],
            rim_power: 3.0,
            rim_threshold: 0.5,
            rim_smoothness: 0.08,
            rim_intensity: 0.4,
            outline_color: [0.08, 0.06, 0.1, 1.0],
            outline_width: 0.015,
            outline_min_distance: 0.5,
            outline_max_distance: 25.0,
            shading_flags: SurfaceShadingFlags::DEFAULT_TOON,
            reception_weights: MaterialReceptionWeights::FULL,
            alpha_mode: AlphaMode::Opaque,
            double_sided: false,
            base_color_texture: None,
            ramp_texture: None,
            normal_texture: None,
        }
    }
}

impl ToonMaterial {
    /// 合法 Cel Ramp 最小分段数。
    pub const MIN_CEL_BANDS: u32 = 2;
    /// 合法 Cel Ramp 最大分段数。
    pub const MAX_CEL_BANDS: u32 = 8;

    /// 设置基础反照率 RGBA 因子。
    #[must_use]
    pub const fn with_base_color(mut self, base_color: [f32; 4]) -> Self {
        self.base_color = base_color;
        self
    }

    /// 设置暗部阴影染色 RGB 乘子。
    #[must_use]
    pub const fn with_shadow_tint(mut self, shadow_tint: [f32; 3]) -> Self {
        self.shadow_tint = shadow_tint;
        self
    }

    /// 设置 Cel Ramp 分段数、主交界阈值与平滑宽度。
    #[must_use]
    pub const fn with_cel_ramp(mut self, bands: u32, threshold: f32, smoothness: f32) -> Self {
        self.cel_bands = bands;
        self.cel_threshold = threshold;
        self.cel_smoothness = smoothness;
        self
    }

    /// 设置阶梯高光颜色、尺寸、平滑度与强度。
    #[must_use]
    pub const fn with_specular(
        mut self,
        color: [f32; 3],
        size: f32,
        smoothness: f32,
        intensity: f32,
    ) -> Self {
        self.specular_color = color;
        self.specular_size = size;
        self.specular_smoothness = smoothness;
        self.specular_intensity = intensity;
        self
    }

    /// 设置视角边缘光颜色、幂次、阈值、平滑度与强度。
    #[must_use]
    pub const fn with_rim(
        mut self,
        color: [f32; 3],
        power: f32,
        threshold: f32,
        smoothness: f32,
        intensity: f32,
    ) -> Self {
        self.rim_color = color;
        self.rim_power = power;
        self.rim_threshold = threshold;
        self.rim_smoothness = smoothness;
        self.rim_intensity = intensity;
        self
    }

    /// 设置反面外扩描边颜色、基础宽度与视距钳制区间。
    #[must_use]
    pub const fn with_outline(
        mut self,
        color: [f32; 4],
        width: f32,
        min_distance: f32,
        max_distance: f32,
    ) -> Self {
        self.outline_color = color;
        self.outline_width = width;
        self.outline_min_distance = min_distance;
        self.outline_max_distance = max_distance;
        self
    }

    /// 设置材质级受光与特性位掩码。
    #[must_use]
    pub const fn with_shading_flags(mut self, flags: SurfaceShadingFlags) -> Self {
        self.shading_flags = flags;
        self
    }

    /// 设置材质级共享阴影/AO/雾效接收权重。
    #[must_use]
    pub const fn with_reception_weights(mut self, weights: MaterialReceptionWeights) -> Self {
        self.reception_weights = weights;
        self
    }

    /// 设置透明裁剪与混合模式。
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

    /// 绑定 Cel Ramp 查找表纹理（自动规范为 [`TextureColorSpace::Srgb`]）。
    #[must_use]
    pub const fn with_ramp_texture(mut self, mut slot: TextureSlot) -> Self {
        slot.color_space = TextureColorSpace::Srgb;
        self.ramp_texture = Some(slot);
        self
    }

    /// 绑定切线空间 `Normal` 纹理（自动规范为 [`TextureColorSpace::Linear`]）。
    #[must_use]
    pub const fn with_normal_texture(mut self, mut slot: TextureSlot) -> Self {
        slot.color_space = TextureColorSpace::Linear;
        self.normal_texture = Some(slot);
        self
    }

    /// 返回钳制至 `[2, 8]` 的 Cel Ramp 分段数。
    #[inline]
    #[must_use]
    pub const fn clamped_cel_bands(&self) -> u32 {
        if self.cel_bands < Self::MIN_CEL_BANDS {
            Self::MIN_CEL_BANDS
        } else if self.cel_bands > Self::MAX_CEL_BANDS {
            Self::MAX_CEL_BANDS
        } else {
            self.cel_bands
        }
    }

    /// 结合自身 [`Self::shading_flags`] 返回最终生效的阴影/AO/雾效接收权重。
    #[inline]
    #[must_use]
    pub fn effective_reception_weights(&self) -> MaterialReceptionWeights {
        self.reception_weights
            .effective_with_flags(self.shading_flags)
    }

    /// 校验全部标量、颜色、描边视距区间、受光权重与透明模式是否有限且位于合法区间。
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
            && self
                .shadow_tint
                .iter()
                .all(|c| c.is_finite() && (0.0..=1.0).contains(c))
            && (Self::MIN_CEL_BANDS..=Self::MAX_CEL_BANDS).contains(&self.cel_bands)
            && self.cel_threshold.is_finite()
            && (0.0..=1.0).contains(&self.cel_threshold)
            && self.cel_smoothness.is_finite()
            && (0.0..=1.0).contains(&self.cel_smoothness)
            && self
                .specular_color
                .iter()
                .all(|c| c.is_finite() && *c >= 0.0)
            && self.specular_size.is_finite()
            && (0.0..=1.0).contains(&self.specular_size)
            && self.specular_smoothness.is_finite()
            && (0.0..=1.0).contains(&self.specular_smoothness)
            && self.specular_intensity.is_finite()
            && self.specular_intensity >= 0.0
            && self.rim_color.iter().all(|c| c.is_finite() && *c >= 0.0)
            && self.rim_power.is_finite()
            && (0.1..=64.0).contains(&self.rim_power)
            && self.rim_threshold.is_finite()
            && (0.0..=1.0).contains(&self.rim_threshold)
            && self.rim_smoothness.is_finite()
            && (0.0..=1.0).contains(&self.rim_smoothness)
            && self.rim_intensity.is_finite()
            && self.rim_intensity >= 0.0
            && self.outline_color[0].is_finite()
            && self.outline_color[0] >= 0.0
            && self.outline_color[1].is_finite()
            && self.outline_color[1] >= 0.0
            && self.outline_color[2].is_finite()
            && self.outline_color[2] >= 0.0
            && self.outline_color[3].is_finite()
            && (0.0..=1.0).contains(&self.outline_color[3])
            && self.outline_width.is_finite()
            && self.outline_width >= 0.0
            && self.outline_min_distance.is_finite()
            && self.outline_min_distance >= 0.0
            && self.outline_max_distance.is_finite()
            && self.outline_max_distance >= self.outline_min_distance
            && self.shading_flags == self.shading_flags.sanitized()
            && self.reception_weights.is_valid()
            && self.alpha_mode.is_valid()
    }

    /// 确定性消毒全部卡通材质参数、描边视距区间、受光权重与贴图色彩空间约定。
    #[must_use]
    pub fn sanitized(self) -> Self {
        let min_dist = sanitize_non_negative(self.outline_min_distance, 0.5);
        let max_dist = sanitize_non_negative(self.outline_max_distance, 25.0).max(min_dist);
        let rim_power = if self.rim_power.is_finite() {
            canonicalize_f32(self.rim_power.clamp(0.1, 64.0))
        } else {
            3.0
        };
        Self {
            base_color: [
                sanitize_non_negative(self.base_color[0], 1.0),
                sanitize_non_negative(self.base_color[1], 1.0),
                sanitize_non_negative(self.base_color[2], 1.0),
                sanitize_unit(self.base_color[3], 1.0),
            ],
            shadow_tint: [
                sanitize_unit(self.shadow_tint[0], 0.55),
                sanitize_unit(self.shadow_tint[1], 0.52),
                sanitize_unit(self.shadow_tint[2], 0.65),
            ],
            cel_bands: self.clamped_cel_bands(),
            cel_threshold: sanitize_unit(self.cel_threshold, 0.5),
            cel_smoothness: sanitize_unit(self.cel_smoothness, 0.04),
            specular_color: [
                sanitize_non_negative(self.specular_color[0], 1.0),
                sanitize_non_negative(self.specular_color[1], 1.0),
                sanitize_non_negative(self.specular_color[2], 1.0),
            ],
            specular_size: sanitize_unit(self.specular_size, 0.15),
            specular_smoothness: sanitize_unit(self.specular_smoothness, 0.02),
            specular_intensity: sanitize_non_negative(self.specular_intensity, 0.35),
            rim_color: [
                sanitize_non_negative(self.rim_color[0], 1.0),
                sanitize_non_negative(self.rim_color[1], 1.0),
                sanitize_non_negative(self.rim_color[2], 1.0),
            ],
            rim_power,
            rim_threshold: sanitize_unit(self.rim_threshold, 0.5),
            rim_smoothness: sanitize_unit(self.rim_smoothness, 0.08),
            rim_intensity: sanitize_non_negative(self.rim_intensity, 0.4),
            outline_color: [
                sanitize_non_negative(self.outline_color[0], 0.08),
                sanitize_non_negative(self.outline_color[1], 0.06),
                sanitize_non_negative(self.outline_color[2], 0.1),
                sanitize_unit(self.outline_color[3], 1.0),
            ],
            outline_width: sanitize_non_negative(self.outline_width, 0.015),
            outline_min_distance: min_dist,
            outline_max_distance: canonicalize_f32(max_dist),
            shading_flags: self.shading_flags.sanitized(),
            reception_weights: self.reception_weights.sanitized(),
            alpha_mode: self.alpha_mode.sanitized(),
            double_sided: self.double_sided,
            base_color_texture: self.base_color_texture.map(|mut slot| {
                slot.color_space = TextureColorSpace::Srgb;
                slot
            }),
            ramp_texture: self.ramp_texture.map(|mut slot| {
                slot.color_space = TextureColorSpace::Srgb;
                slot
            }),
            normal_texture: self.normal_texture.map(|mut slot| {
                slot.color_space = TextureColorSpace::Linear;
                slot
            }),
        }
    }
}

/// 清漆（Clearcoat）PBR 材质扩展参数（对应 256B `PbrMaterialSlot` 偏移 `80..128`）。
///
/// 在基础 PBR 微表面之上叠加一层高光泽透明清漆膜，采用能量守恒双层 BRDF：
/// 清漆层 Fresnel 反射将按比例衰减底层漫反射与镜面反射能量。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClearcoatExtension {
    /// 清漆覆盖强度因子（`[0.0, 1.0]`，默认 `1.0`；`0.0` 等效关闭）。
    pub factor: f32,
    /// 清漆层微表面粗糙度（`[0.045, 1.0]`，默认 `0.1`）。
    pub roughness: f32,
    /// 清漆介质折射率 IOR（`[1.0, 3.0]`，默认 `1.5`，对应 `F0 = 0.04`）。
    pub ior: f32,
    /// 清漆层切线空间法线缩放系数（默认 `1.0`）。
    pub normal_scale: f32,
    /// 清漆层线性 RGB 染色乘子（默认 `[1.0, 1.0, 1.0]` 无偏色）。
    pub tint: [f32; 3],
    /// 可选线性清漆强度贴图槽位。
    pub factor_texture: Option<TextureSlot>,
    /// 可选线性清漆粗糙度贴图槽位。
    pub roughness_texture: Option<TextureSlot>,
    /// 可选线性清漆切线空间法线贴图槽位。
    pub normal_texture: Option<TextureSlot>,
    /// 可选 Bindless 采样器索引（`None` 时编码为 `u32::MAX`）。
    pub sampler_index: Option<u32>,
}

impl Default for ClearcoatExtension {
    fn default() -> Self {
        Self {
            factor: 1.0,
            roughness: 0.1,
            ior: 1.5,
            normal_scale: 1.0,
            tint: [1.0, 1.0, 1.0],
            factor_texture: None,
            roughness_texture: None,
            normal_texture: None,
            sampler_index: None,
        }
    }
}

impl ClearcoatExtension {
    /// 清漆层最小允许粗糙度下限（与 256B 布局契约 `[0.045, 1.0]` 对齐）。
    pub const MIN_ROUGHNESS: f32 = 0.045;

    /// 显式构造清漆扩展（指定强度因子与粗糙度）。
    #[must_use]
    pub const fn new(factor: f32, roughness: f32) -> Self {
        Self {
            factor,
            roughness,
            ior: 1.5,
            normal_scale: 1.0,
            tint: [1.0, 1.0, 1.0],
            factor_texture: None,
            roughness_texture: None,
            normal_texture: None,
            sampler_index: None,
        }
    }

    /// 设置清漆折射率 IOR。
    #[must_use]
    pub const fn with_ior(mut self, ior: f32) -> Self {
        self.ior = ior;
        self
    }

    /// 设置清漆法线扰动缩放系数。
    #[must_use]
    pub const fn with_normal_scale(mut self, normal_scale: f32) -> Self {
        self.normal_scale = normal_scale;
        self
    }

    /// 设置清漆线性 RGB 染色乘子。
    #[must_use]
    pub const fn with_tint(mut self, tint: [f32; 3]) -> Self {
        self.tint = tint;
        self
    }

    /// 绑定清漆强度贴图（自动规范为线性空间）。
    #[must_use]
    pub const fn with_factor_texture(mut self, mut slot: TextureSlot) -> Self {
        slot.color_space = TextureColorSpace::Linear;
        self.factor_texture = Some(slot);
        self
    }

    /// 绑定清漆粗糙度贴图（自动规范为线性空间）。
    #[must_use]
    pub const fn with_roughness_texture(mut self, mut slot: TextureSlot) -> Self {
        slot.color_space = TextureColorSpace::Linear;
        self.roughness_texture = Some(slot);
        self
    }

    /// 绑定清漆法线贴图（自动规范为线性空间）。
    #[must_use]
    pub const fn with_normal_texture(mut self, mut slot: TextureSlot) -> Self {
        slot.color_space = TextureColorSpace::Linear;
        self.normal_texture = Some(slot);
        self
    }

    /// 设置 Bindless 采样器索引。
    #[must_use]
    pub const fn with_sampler_index(mut self, sampler_index: u32) -> Self {
        self.sampler_index = Some(sampler_index);
        self
    }

    /// 返回钳制至 `[0.0, 1.0]` 的清漆强度因子（非有限值回退 `0.0`）。
    #[must_use]
    pub fn clamped_factor(&self) -> f32 {
        sanitize_unit(self.factor, 0.0)
    }

    /// 返回钳制至 `[0.045, 1.0]` 的清漆粗糙度（非有限值回退 `0.1`）。
    #[must_use]
    pub fn clamped_roughness(&self) -> f32 {
        if self.roughness.is_finite() {
            canonicalize_f32(self.roughness.clamp(Self::MIN_ROUGHNESS, 1.0))
        } else {
            0.1
        }
    }

    /// 返回钳制至 `[1.0, 3.0]` 的清漆折射率（非有限值回退 `1.5`）。
    #[must_use]
    pub fn clamped_ior(&self) -> f32 {
        if self.ior.is_finite() {
            canonicalize_f32(self.ior.clamp(1.0, 3.0))
        } else {
            1.5
        }
    }

    /// 返回消毒后的清漆法线缩放系数（非有限值回退 `1.0`）。
    #[must_use]
    pub fn clamped_normal_scale(&self) -> f32 {
        sanitize_finite(self.normal_scale, 1.0)
    }

    /// 返回消毒后的清漆染色 RGB（非负有限值，非有限回退 `1.0`）。
    #[must_use]
    pub fn clamped_tint(&self) -> [f32; 3] {
        [
            sanitize_non_negative(self.tint[0], 1.0),
            sanitize_non_negative(self.tint[1], 1.0),
            sanitize_non_negative(self.tint[2], 1.0),
        ]
    }

    /// 校验全部清漆参数是否有限且处于物理合法区间。
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.factor.is_finite()
            && (0.0..=1.0).contains(&self.factor)
            && self.roughness.is_finite()
            && (Self::MIN_ROUGHNESS..=1.0).contains(&self.roughness)
            && self.ior.is_finite()
            && (1.0..=3.0).contains(&self.ior)
            && self.normal_scale.is_finite()
            && self.tint.iter().all(|c| c.is_finite() && *c >= 0.0)
    }

    /// 确定性消毒清漆参数与贴图色彩空间约定。
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            factor: self.clamped_factor(),
            roughness: self.clamped_roughness(),
            ior: self.clamped_ior(),
            normal_scale: self.clamped_normal_scale(),
            tint: self.clamped_tint(),
            factor_texture: self.factor_texture.map(|mut slot| {
                slot.color_space = TextureColorSpace::Linear;
                slot
            }),
            roughness_texture: self.roughness_texture.map(|mut slot| {
                slot.color_space = TextureColorSpace::Linear;
                slot
            }),
            normal_texture: self.normal_texture.map(|mut slot| {
                slot.color_space = TextureColorSpace::Linear;
                slot
            }),
            sampler_index: self.sampler_index,
        }
    }
}

/// 次表面散射（Subsurface Scattering / SSS）PBR 材质扩展参数（对应 256B `PbrMaterialSlot` 偏移 `128..176`）。
///
/// 采用实时 Wrap Diffuse + 视角相关背光透射近似，适用于皮肤、玉石、蜡质与叶片等半透介质。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SubsurfaceExtension {
    /// 次表面散射线性 RGB 颜色（默认暖红色 `[1.0, 0.35, 0.2]`）。
    pub scatter_color: [f32; 3],
    /// 次表面散射综合强度因子（`[0.0, 1.0]`，默认 `0.5`；`0.0` 等效关闭）。
    pub strength: f32,
    /// 局部薄壁透射缩放系数（`>= 0.0`，默认 `1.0`）。
    pub thickness_scale: f32,
    /// 表面法线对背光透射方向的扰动因子（`[0.0, 1.0]`，默认 `0.35`）。
    pub distortion: f32,
    /// 背光透射视角衰减幂次（`[0.1, 64.0]`，默认 `2.0`）。
    pub power: f32,
    /// 环境次表面补光项（`[0.0, 1.0]`，默认 `0.15`）。
    pub ambient_scatter: f32,
    /// 可选线性厚度/透射贴图槽位。
    pub thickness_texture: Option<TextureSlot>,
    /// 可选线性散射 Profile LUT 贴图槽位。
    pub profile_lut_texture: Option<TextureSlot>,
    /// 可选 Bindless 采样器索引（`None` 时编码为 `u32::MAX`）。
    pub sampler_index: Option<u32>,
    /// 预留散射 Profile ID（默认 `0`）。
    pub profile_id: u32,
}

impl Default for SubsurfaceExtension {
    fn default() -> Self {
        Self {
            scatter_color: [1.0, 0.35, 0.2],
            strength: 0.5,
            thickness_scale: 1.0,
            distortion: 0.35,
            power: 2.0,
            ambient_scatter: 0.15,
            thickness_texture: None,
            profile_lut_texture: None,
            sampler_index: None,
            profile_id: 0,
        }
    }
}

impl SubsurfaceExtension {
    /// 显式构造次表面散射扩展（指定线性散射颜色与强度）。
    #[must_use]
    pub const fn new(scatter_color: [f32; 3], strength: f32) -> Self {
        Self {
            scatter_color,
            strength,
            thickness_scale: 1.0,
            distortion: 0.35,
            power: 2.0,
            ambient_scatter: 0.15,
            thickness_texture: None,
            profile_lut_texture: None,
            sampler_index: None,
            profile_id: 0,
        }
    }

    /// 设置局部透射厚度缩放系数。
    #[must_use]
    pub const fn with_thickness_scale(mut self, thickness_scale: f32) -> Self {
        self.thickness_scale = thickness_scale;
        self
    }

    /// 设置法线扰动系数。
    #[must_use]
    pub const fn with_distortion(mut self, distortion: f32) -> Self {
        self.distortion = distortion;
        self
    }

    /// 设置背光透射幂次。
    #[must_use]
    pub const fn with_power(mut self, power: f32) -> Self {
        self.power = power;
        self
    }

    /// 设置环境散射补光项。
    #[must_use]
    pub const fn with_ambient_scatter(mut self, ambient_scatter: f32) -> Self {
        self.ambient_scatter = ambient_scatter;
        self
    }

    /// 绑定厚度贴图（自动规范为线性空间）。
    #[must_use]
    pub const fn with_thickness_texture(mut self, mut slot: TextureSlot) -> Self {
        slot.color_space = TextureColorSpace::Linear;
        self.thickness_texture = Some(slot);
        self
    }

    /// 绑定散射 Profile LUT 贴图（自动规范为线性空间）。
    #[must_use]
    pub const fn with_profile_lut_texture(mut self, mut slot: TextureSlot) -> Self {
        slot.color_space = TextureColorSpace::Linear;
        self.profile_lut_texture = Some(slot);
        self
    }

    /// 设置 Bindless 采样器索引。
    #[must_use]
    pub const fn with_sampler_index(mut self, sampler_index: u32) -> Self {
        self.sampler_index = Some(sampler_index);
        self
    }

    /// 设置散射 Profile 编号。
    #[must_use]
    pub const fn with_profile_id(mut self, profile_id: u32) -> Self {
        self.profile_id = profile_id;
        self
    }

    /// 返回消毒后的线性散射 RGB（非负有限值，非有限回退默认值）。
    #[must_use]
    pub fn clamped_scatter_color(&self) -> [f32; 3] {
        [
            sanitize_non_negative(self.scatter_color[0], 1.0),
            sanitize_non_negative(self.scatter_color[1], 0.35),
            sanitize_non_negative(self.scatter_color[2], 0.2),
        ]
    }

    /// 返回钳制至 `[0.0, 1.0]` 的散射强度（非有限值回退 `0.0`）。
    #[must_use]
    pub fn clamped_strength(&self) -> f32 {
        sanitize_unit(self.strength, 0.0)
    }

    /// 返回非负有限厚度缩放系数（非有限值回退 `1.0`）。
    #[must_use]
    pub fn clamped_thickness_scale(&self) -> f32 {
        sanitize_non_negative(self.thickness_scale, 1.0)
    }

    /// 返回钳制至 `[0.0, 1.0]` 的法线扰动系数（非有限值回退 `0.35`）。
    #[must_use]
    pub fn clamped_distortion(&self) -> f32 {
        sanitize_unit(self.distortion, 0.35)
    }

    /// 返回钳制至 `[0.1, 64.0]` 的透射幂次（非有限值回退 `2.0`）。
    #[must_use]
    pub fn clamped_power(&self) -> f32 {
        if self.power.is_finite() {
            canonicalize_f32(self.power.clamp(0.1, 64.0))
        } else {
            2.0
        }
    }

    /// 返回钳制至 `[0.0, 1.0]` 的环境散射项（非有限值回退 `0.15`）。
    #[must_use]
    pub fn clamped_ambient_scatter(&self) -> f32 {
        sanitize_unit(self.ambient_scatter, 0.15)
    }

    /// 校验全部次表面散射参数是否有限且处于合法区间。
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.scatter_color
            .iter()
            .all(|c| c.is_finite() && *c >= 0.0)
            && self.strength.is_finite()
            && (0.0..=1.0).contains(&self.strength)
            && self.thickness_scale.is_finite()
            && self.thickness_scale >= 0.0
            && self.distortion.is_finite()
            && (0.0..=1.0).contains(&self.distortion)
            && self.power.is_finite()
            && (0.1..=64.0).contains(&self.power)
            && self.ambient_scatter.is_finite()
            && (0.0..=1.0).contains(&self.ambient_scatter)
    }

    /// 确定性消毒次表面散射参数与贴图色彩空间约定。
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            scatter_color: self.clamped_scatter_color(),
            strength: self.clamped_strength(),
            thickness_scale: self.clamped_thickness_scale(),
            distortion: self.clamped_distortion(),
            power: self.clamped_power(),
            ambient_scatter: self.clamped_ambient_scatter(),
            thickness_texture: self.thickness_texture.map(|mut slot| {
                slot.color_space = TextureColorSpace::Linear;
                slot
            }),
            profile_lut_texture: self.profile_lut_texture.map(|mut slot| {
                slot.color_space = TextureColorSpace::Linear;
                slot
            }),
            sampler_index: self.sampler_index,
            profile_id: self.profile_id,
        }
    }
}

/// 各向异性（Anisotropy）PBR 材质扩展参数（对应 256B `PbrMaterialSlot` 偏移 `176..224`）。
///
/// 基于切线/副切线旋转坐标系构建 Anisotropic GGX 微表面分布，适用于拉丝金属、唱片纹与发丝高光。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AnisotropyExtension {
    /// 各向异性拉伸强度（`[-1.0, 1.0]`，正值沿切线拉伸、负值沿副切线拉伸，`0.0` 退化为各向同性）。
    pub strength: f32,
    /// 切线坐标系旋转角（弧度，默认 `0.0`）。
    pub rotation: f32,
    /// 切线方向对应的 UV 通道索引（默认 `0`）。
    pub tangent_uv_channel: u32,
    /// 可选线性各向异性强度贴图槽位。
    pub anisotropy_texture: Option<TextureSlot>,
    /// 可选线性各向异性方向贴图槽位。
    pub direction_texture: Option<TextureSlot>,
    /// 可选 Bindless 采样器索引（`None` 时编码为 `u32::MAX`）。
    pub sampler_index: Option<u32>,
}

impl Default for AnisotropyExtension {
    fn default() -> Self {
        Self {
            strength: 0.5,
            rotation: 0.0,
            tangent_uv_channel: 0,
            anisotropy_texture: None,
            direction_texture: None,
            sampler_index: None,
        }
    }
}

impl AnisotropyExtension {
    /// 显式构造各向异性扩展（指定强度与旋转弧度）。
    #[must_use]
    pub const fn new(strength: f32, rotation: f32) -> Self {
        Self {
            strength,
            rotation,
            tangent_uv_channel: 0,
            anisotropy_texture: None,
            direction_texture: None,
            sampler_index: None,
        }
    }

    /// 设置切线 UV 通道编号。
    #[must_use]
    pub const fn with_tangent_uv_channel(mut self, channel: u32) -> Self {
        self.tangent_uv_channel = channel;
        self
    }

    /// 绑定各向异性强度贴图（自动规范为线性空间）。
    #[must_use]
    pub const fn with_anisotropy_texture(mut self, mut slot: TextureSlot) -> Self {
        slot.color_space = TextureColorSpace::Linear;
        self.anisotropy_texture = Some(slot);
        self
    }

    /// 绑定各向异性方向贴图（自动规范为线性空间）。
    #[must_use]
    pub const fn with_direction_texture(mut self, mut slot: TextureSlot) -> Self {
        slot.color_space = TextureColorSpace::Linear;
        self.direction_texture = Some(slot);
        self
    }

    /// 设置 Bindless 采样器索引。
    #[must_use]
    pub const fn with_sampler_index(mut self, sampler_index: u32) -> Self {
        self.sampler_index = Some(sampler_index);
        self
    }

    /// 返回钳制至 `[-1.0, 1.0]` 的各向异性强度（非有限值回退 `0.0`）。
    #[must_use]
    pub fn clamped_strength(&self) -> f32 {
        if self.strength.is_finite() {
            canonicalize_f32(self.strength.clamp(-1.0, 1.0))
        } else {
            0.0
        }
    }

    /// 返回消毒后的切线旋转角（弧度，非有限值回退 `0.0`）。
    #[must_use]
    pub fn clamped_rotation(&self) -> f32 {
        sanitize_finite(self.rotation, 0.0)
    }

    /// 返回预先计算好的 `(cos(rotation), sin(rotation))` 旋转向量。
    #[must_use]
    pub fn rotation_cos_sin(&self) -> (f32, f32) {
        let angle = self.clamped_rotation();
        (canonicalize_f32(angle.cos()), canonicalize_f32(angle.sin()))
    }

    /// 校验全部各向异性参数是否有限且处于合法区间。
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.strength.is_finite()
            && (-1.0..=1.0).contains(&self.strength)
            && self.rotation.is_finite()
    }

    /// 确定性消毒各向异性参数与贴图色彩空间约定。
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            strength: self.clamped_strength(),
            rotation: self.clamped_rotation(),
            tangent_uv_channel: self.tangent_uv_channel,
            anisotropy_texture: self.anisotropy_texture.map(|mut slot| {
                slot.color_space = TextureColorSpace::Linear;
                slot
            }),
            direction_texture: self.direction_texture.map(|mut slot| {
                slot.color_space = TextureColorSpace::Linear;
                slot
            }),
            sampler_index: self.sampler_index,
        }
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
    /// 可选清漆（Clearcoat）双层高光扩展（默认 `None`，零额外带宽与 ALU 开销）。
    pub clearcoat: Option<ClearcoatExtension>,
    /// 可选次表面散射（Subsurface Scattering）扩展（默认 `None`，零额外带宽与 ALU 开销）。
    pub subsurface: Option<SubsurfaceExtension>,
    /// 可选各向异性（Anisotropy）微表面扩展（默认 `None`，零额外带宽与 ALU 开销）。
    pub anisotropy: Option<AnisotropyExtension>,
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
            clearcoat: None,
            subsurface: None,
            anisotropy: None,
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

    /// 启用清漆（Clearcoat）材质扩展。
    #[must_use]
    pub const fn with_clearcoat(mut self, clearcoat: ClearcoatExtension) -> Self {
        self.clearcoat = Some(clearcoat);
        self
    }

    /// 启用次表面散射（Subsurface Scattering）材质扩展。
    #[must_use]
    pub const fn with_subsurface(mut self, subsurface: SubsurfaceExtension) -> Self {
        self.subsurface = Some(subsurface);
        self
    }

    /// 启用各向异性（Anisotropy）材质扩展。
    #[must_use]
    pub const fn with_anisotropy(mut self, anisotropy: AnisotropyExtension) -> Self {
        self.anisotropy = Some(anisotropy);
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
            && self
                .clearcoat
                .as_ref()
                .is_none_or(ClearcoatExtension::is_valid)
            && self
                .subsurface
                .as_ref()
                .is_none_or(SubsurfaceExtension::is_valid)
            && self
                .anisotropy
                .as_ref()
                .is_none_or(AnisotropyExtension::is_valid)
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
            clearcoat: self.clearcoat.map(ClearcoatExtension::sanitized),
            subsurface: self.subsurface.map(SubsurfaceExtension::sanitized),
            anisotropy: self.anisotropy.map(AnisotropyExtension::sanitized),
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
            clearcoat: None,
            subsurface: None,
            anisotropy: None,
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
        assert!(decoded.clearcoat.is_none());
        assert!(decoded.subsurface.is_none());
        assert!(decoded.anisotropy.is_none());
    }

    #[test]
    fn pbr_material_extensions_validate_sanitize_and_roundtrip_json() {
        use super::{AnisotropyExtension, ClearcoatExtension, SubsurfaceExtension};

        let mat = PbrMaterial::default()
            .with_clearcoat(
                ClearcoatExtension::new(0.85, 0.08)
                    .with_ior(1.6)
                    .with_tint([0.95, 0.98, 1.0])
                    .with_factor_texture(TextureSlot::srgb(10)),
            )
            .with_subsurface(
                SubsurfaceExtension::new([1.0, 0.25, 0.15], 0.7)
                    .with_thickness_scale(0.8)
                    .with_distortion(0.4)
                    .with_power(3.0)
                    .with_ambient_scatter(0.2),
            )
            .with_anisotropy(
                AnisotropyExtension::new(0.75, core::f32::consts::FRAC_PI_4)
                    .with_tangent_uv_channel(1),
            );
        assert!(mat.is_valid());

        let json = serde_json::to_string(&mat).expect("serialize pbr extensions");
        let back: PbrMaterial = serde_json::from_str(&json).expect("deserialize pbr extensions");
        assert_eq!(back, mat);
        assert_eq!(
            back.clearcoat
                .expect("clearcoat")
                .factor_texture
                .expect("factor tex")
                .color_space,
            TextureColorSpace::Linear
        );

        let dirty = PbrMaterial::default()
            .with_clearcoat(ClearcoatExtension {
                factor: 2.0,
                roughness: 0.001,
                ior: f32::NAN,
                normal_scale: f32::INFINITY,
                tint: [-1.0, f32::NAN, 0.5],
                ..ClearcoatExtension::default()
            })
            .with_subsurface(SubsurfaceExtension {
                scatter_color: [-0.5, f32::NAN, 0.8],
                strength: f32::INFINITY,
                thickness_scale: -2.0,
                distortion: 5.0,
                power: 0.01,
                ambient_scatter: -0.5,
                ..SubsurfaceExtension::default()
            })
            .with_anisotropy(AnisotropyExtension {
                strength: -2.5,
                rotation: f32::NAN,
                ..AnisotropyExtension::default()
            });
        assert!(!dirty.is_valid());
        let clean = dirty.sanitized();
        assert!(clean.is_valid());
        let cc = clean.clearcoat.expect("sanitized clearcoat");
        assert_eq!(cc.factor, 1.0);
        assert_eq!(cc.roughness, ClearcoatExtension::MIN_ROUGHNESS);
        assert_eq!(cc.ior, 1.5);
        assert_eq!(cc.normal_scale, 1.0);
        assert_eq!(cc.tint, [0.0, 1.0, 0.5]);

        let sss = clean.subsurface.expect("sanitized subsurface");
        assert_eq!(sss.scatter_color, [0.0, 0.35, 0.8]);
        assert_eq!(sss.strength, 0.0);
        assert_eq!(sss.thickness_scale, 0.0);
        assert_eq!(sss.distortion, 1.0);
        assert_eq!(sss.power, 0.1);
        assert_eq!(sss.ambient_scatter, 0.0);

        let aniso = clean.anisotropy.expect("sanitized anisotropy");
        assert_eq!(aniso.strength, -1.0);
        assert_eq!(aniso.rotation, 0.0);
        assert_eq!(aniso.rotation_cos_sin(), (1.0, 0.0));
    }
}
