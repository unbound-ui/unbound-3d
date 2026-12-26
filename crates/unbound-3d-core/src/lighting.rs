//! 画风中立的多光源核心数据契约、确定性参数清洗与 std140/std430 对齐 GPU 缓冲布局。
//!
//! 本模块纯 CPU、零 Vulkan 依赖，作为 `unbound-3d` 光源描述与 GPU 打包的单一真源，
//! 内存布局与 `crates/unbound-3d-render/shaders/modules/unbound/lighting.slang` 字节级一致。

use core::f32::consts::FRAC_PI_2;
use core::fmt;

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::material::sanitize_linear_color;

/// 允许的最大发光强度上限（防止极端值引发半精度浮点溢出）。
pub const MAX_LIGHT_INTENSITY: f32 = 1_000_000.0;
/// 允许的最大局部光源衰减半径上限（世界单位）。
pub const MAX_LIGHT_RANGE: f32 = 100_000.0;
/// 聚光灯外锥半角最小有效值（弧度）。
pub const MIN_SPOT_CONE_ANGLE_RAD: f32 = 1e-4;
/// 聚光灯外锥半角最大有效值（`PI / 2` 弧度，即半球）。
pub const MAX_SPOT_CONE_ANGLE_RAD: f32 = FRAC_PI_2;
/// 方向向量归一化所需的最小平方长度阈值。
pub const MIN_LIGHT_DIRECTION_LEN_SQ: f32 = 1e-10;
/// 聚光灯内外锥余弦差最小分母，避免除零。
const MIN_CONE_COS_DELTA: f32 = 1e-4;

/// GPU 光源缓冲中方向光固定容量（与 `lighting.slang` 中 `MAX_DIRECTIONAL_LIGHTS` 对齐）。
pub const MAX_GPU_DIRECTIONAL_LIGHTS: usize = 4;
/// GPU 光源缓冲中点光源固定容量（与 `lighting.slang` 中 `MAX_POINT_LIGHTS` 对齐）。
pub const MAX_GPU_POINT_LIGHTS: usize = 64;
/// GPU 光源缓冲中聚光灯固定容量（与 `lighting.slang` 中 `MAX_SPOT_LIGHTS` 对齐）。
pub const MAX_GPU_SPOT_LIGHTS: usize = 64;

/// 光源参数显式校验错误（Fail-Fast 诊断）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightValidationError {
    /// 世界空间位置包含 `NaN` 或无穷大。
    NonFinitePosition,
    /// 世界空间方向包含 `NaN` 或无穷大。
    NonFiniteDirection,
    /// 世界空间方向向量长度接近零，无法归一化。
    ZeroLengthDirection,
    /// 线性 RGB 颜色包含 `NaN` 或无穷大，或存在负分量。
    InvalidColor,
    /// 发光强度为非有限值或小于等于零。
    InvalidIntensity,
    /// 作用半径为非有限值或小于等于零。
    InvalidRange,
    /// 聚光灯内/外锥角为非有限值、负值或超出有效区间。
    InvalidConeAngle,
    /// 聚光灯内锥角大于外锥角（锥角反转）。
    InvertedConeAngles,
}

impl fmt::Display for LightValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinitePosition => f.write_str("light position must be finite"),
            Self::NonFiniteDirection => f.write_str("light direction must be finite"),
            Self::ZeroLengthDirection => f.write_str("light direction must be non-zero"),
            Self::InvalidColor => f.write_str("light color components must be finite and >= 0"),
            Self::InvalidIntensity => f.write_str("light intensity must be finite and > 0"),
            Self::InvalidRange => f.write_str("light range must be finite and > 0"),
            Self::InvalidConeAngle => f.write_str("spot light cone angle is out of valid range"),
            Self::InvertedConeAngles => {
                f.write_str("spot light inner cone angle must not exceed outer cone angle")
            }
        }
    }
}

impl std::error::Error for LightValidationError {}

/// 全向局部点光源描述（画风中立，支持 PBR / Toon / 体积雾复用）。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PointLightDesc {
    /// 世界空间光源位置。
    pub position: [f32; 3],
    /// 线性 RGB 光色（有效区间 `[0.0, 1.0]`）。
    pub color: [f32; 3],
    /// 发光强度倍率（需为有限正数）。
    pub intensity: f32,
    /// 有效衰减半径（世界单位，需为有限正数）。
    pub range: f32,
    /// 是否投射阴影。
    pub cast_shadows: bool,
    /// 是否启用该光源。
    pub enabled: bool,
}

impl Default for PointLightDesc {
    fn default() -> Self {
        Self {
            position: [0.0, 2.0, 0.0],
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            range: 10.0,
            cast_shadows: false,
            enabled: true,
        }
    }
}

impl PointLightDesc {
    /// 构造默认启用的点光源描述。
    #[must_use]
    pub const fn new(position: [f32; 3], color: [f32; 3], intensity: f32, range: f32) -> Self {
        Self {
            position,
            color,
            intensity,
            range,
            cast_shadows: false,
            enabled: true,
        }
    }

    /// 设置是否投射阴影。
    #[must_use]
    pub const fn with_cast_shadows(mut self, cast_shadows: bool) -> Self {
        self.cast_shadows = cast_shadows;
        self
    }

    /// 设置启用开关。
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// 严格校验点光源参数，发现非法值立即返回具体错误。
    pub fn validate(&self) -> Result<(), LightValidationError> {
        if !vec3_is_finite(self.position) {
            return Err(LightValidationError::NonFinitePosition);
        }
        if !color_is_valid(self.color) {
            return Err(LightValidationError::InvalidColor);
        }
        if !self.intensity.is_finite() || self.intensity <= 0.0 {
            return Err(LightValidationError::InvalidIntensity);
        }
        if !self.range.is_finite() || self.range <= 0.0 {
            return Err(LightValidationError::InvalidRange);
        }
        Ok(())
    }

    /// 判断点光源参数是否满足严格校验条件。
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.validate().is_ok()
    }

    /// 执行确定性参数清洗：禁用或不可恢复的退化输入返回 `None`，其余钳制至安全物理区间。
    #[must_use]
    pub fn sanitized(&self) -> Option<Self> {
        if !self.enabled {
            return None;
        }
        if !vec3_is_finite(self.position) {
            return None;
        }
        if !self.intensity.is_finite() || self.intensity <= 0.0 {
            return None;
        }
        if !self.range.is_finite() || self.range <= 0.0 {
            return None;
        }
        let color = sanitize_linear_color(self.color);
        Some(Self {
            position: self.position,
            color,
            intensity: self.intensity.min(MAX_LIGHT_INTENSITY),
            range: self.range.min(MAX_LIGHT_RANGE),
            cast_shadows: self.cast_shadows,
            enabled: true,
        })
    }

    /// 将清洗后的点光源直接打包为 GPU 布局结构体（非法或禁用时返回 `None`）。
    #[must_use]
    pub fn to_gpu(&self) -> Option<GpuPointLight> {
        let clean = self.sanitized()?;
        Some(GpuPointLight::from_sanitized(
            clean.position,
            clean.range,
            clean.color,
            clean.intensity,
        ))
    }
}

/// 锥形局部聚光灯描述（画风中立，支持内外锥角平滑衰减与防反转清洗）。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpotLightDesc {
    /// 世界空间光源位置（圆锥顶点）。
    pub position: [f32; 3],
    /// 世界空间光线传播方向（从光源指向被照场景）。
    pub direction: [f32; 3],
    /// 线性 RGB 光色（有效区间 `[0.0, 1.0]`）。
    pub color: [f32; 3],
    /// 发光强度倍率（需为有限正数）。
    pub intensity: f32,
    /// 有效衰减半径（世界单位，需为有限正数）。
    pub range: f32,
    /// 内锥半角（弧度，`[0.0, outer_cone_angle_rad]`）。
    pub inner_cone_angle_rad: f32,
    /// 外锥半角（弧度，`(MIN_SPOT_CONE_ANGLE_RAD, PI / 2]`）。
    pub outer_cone_angle_rad: f32,
    /// 是否投射阴影。
    pub cast_shadows: bool,
    /// 是否启用该光源。
    pub enabled: bool,
}

impl Default for SpotLightDesc {
    fn default() -> Self {
        Self {
            position: [0.0, 4.0, 0.0],
            direction: [0.0, -1.0, 0.0],
            color: [1.0, 1.0, 1.0],
            intensity: 2.0,
            range: 15.0,
            inner_cone_angle_rad: 0.35,
            outer_cone_angle_rad: 0.65,
            cast_shadows: false,
            enabled: true,
        }
    }
}

impl SpotLightDesc {
    /// 构造默认启用的聚光灯描述。
    #[must_use]
    pub const fn new(
        position: [f32; 3],
        direction: [f32; 3],
        color: [f32; 3],
        intensity: f32,
        range: f32,
        inner_cone_angle_rad: f32,
        outer_cone_angle_rad: f32,
    ) -> Self {
        Self {
            position,
            direction,
            color,
            intensity,
            range,
            inner_cone_angle_rad,
            outer_cone_angle_rad,
            cast_shadows: false,
            enabled: true,
        }
    }

    /// 设置是否投射阴影。
    #[must_use]
    pub const fn with_cast_shadows(mut self, cast_shadows: bool) -> Self {
        self.cast_shadows = cast_shadows;
        self
    }

    /// 设置启用开关。
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// 严格校验聚光灯参数（含方向非零、内外锥角范围与防反转校验）。
    pub fn validate(&self) -> Result<(), LightValidationError> {
        if !vec3_is_finite(self.position) {
            return Err(LightValidationError::NonFinitePosition);
        }
        if !vec3_is_finite(self.direction) {
            return Err(LightValidationError::NonFiniteDirection);
        }
        if normalize_vec3(self.direction).is_none() {
            return Err(LightValidationError::ZeroLengthDirection);
        }
        if !color_is_valid(self.color) {
            return Err(LightValidationError::InvalidColor);
        }
        if !self.intensity.is_finite() || self.intensity <= 0.0 {
            return Err(LightValidationError::InvalidIntensity);
        }
        if !self.range.is_finite() || self.range <= 0.0 {
            return Err(LightValidationError::InvalidRange);
        }
        if !self.outer_cone_angle_rad.is_finite()
            || self.outer_cone_angle_rad <= MIN_SPOT_CONE_ANGLE_RAD
            || self.outer_cone_angle_rad > MAX_SPOT_CONE_ANGLE_RAD
        {
            return Err(LightValidationError::InvalidConeAngle);
        }
        if !self.inner_cone_angle_rad.is_finite() || self.inner_cone_angle_rad < 0.0 {
            return Err(LightValidationError::InvalidConeAngle);
        }
        if self.inner_cone_angle_rad > self.outer_cone_angle_rad {
            return Err(LightValidationError::InvertedConeAngles);
        }
        Ok(())
    }

    /// 判断聚光灯参数是否满足严格校验条件。
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.validate().is_ok()
    }

    /// 执行确定性参数清洗：自动归一化方向、钳制半径与强度，并对内外锥角反转做确定性防护。
    ///
    /// 当 `inner_cone_angle_rad > outer_cone_angle_rad` 时，将内锥角钳制至外锥角以保证
    /// `0.0 <= inner <= outer <= PI / 2` 且 `cos(inner) >= cos(outer)`。
    #[must_use]
    pub fn sanitized(&self) -> Option<Self> {
        if !self.enabled {
            return None;
        }
        if !vec3_is_finite(self.position) {
            return None;
        }
        let direction = normalize_vec3(self.direction)?;
        if !self.intensity.is_finite() || self.intensity <= 0.0 {
            return None;
        }
        if !self.range.is_finite() || self.range <= 0.0 {
            return None;
        }
        if !self.outer_cone_angle_rad.is_finite()
            || self.outer_cone_angle_rad <= MIN_SPOT_CONE_ANGLE_RAD
        {
            return None;
        }
        let outer = self
            .outer_cone_angle_rad
            .clamp(MIN_SPOT_CONE_ANGLE_RAD, MAX_SPOT_CONE_ANGLE_RAD);
        let inner = if self.inner_cone_angle_rad.is_finite() {
            self.inner_cone_angle_rad.clamp(0.0, outer)
        } else {
            0.0
        };
        let color = sanitize_linear_color(self.color);
        Some(Self {
            position: self.position,
            direction,
            color,
            intensity: self.intensity.min(MAX_LIGHT_INTENSITY),
            range: self.range.min(MAX_LIGHT_RANGE),
            inner_cone_angle_rad: inner,
            outer_cone_angle_rad: outer,
            cast_shadows: self.cast_shadows,
            enabled: true,
        })
    }

    /// 返回清洗后的 `(cos_inner, cos_outer)`，保证 `cos_inner >= cos_outer`。
    #[must_use]
    pub fn cone_cosines(&self) -> (f32, f32) {
        let outer = if self.outer_cone_angle_rad.is_finite() {
            self.outer_cone_angle_rad
                .clamp(MIN_SPOT_CONE_ANGLE_RAD, MAX_SPOT_CONE_ANGLE_RAD)
        } else {
            MAX_SPOT_CONE_ANGLE_RAD
        };
        let inner = if self.inner_cone_angle_rad.is_finite() {
            self.inner_cone_angle_rad.clamp(0.0, outer)
        } else {
            0.0
        };
        (inner.cos(), outer.cos())
    }

    /// 将清洗后的聚光灯直接打包为 GPU 布局结构体（非法或禁用时返回 `None`）。
    #[must_use]
    pub fn to_gpu(&self) -> Option<GpuSpotLight> {
        let clean = self.sanitized()?;
        Some(GpuSpotLight::from_sanitized(
            clean.position,
            clean.direction,
            clean.range,
            clean.color,
            clean.intensity,
            clean.inner_cone_angle_rad,
            clean.outer_cone_angle_rad,
            clean.cast_shadows,
        ))
    }
}

/// GPU 平行光参数块（std140/std430 字节一致，32 字节，16 字节对齐）。
///
/// 对应 `unbound/lighting.slang` 中的 `DirectionalLight`。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
pub struct GpuDirectionalLight {
    /// `xyz` 为指向光源的归一化方向，`w` 为发光强度。
    pub dir_intensity: [f32; 4],
    /// `xyz` 为线性光色，`w` 为环境光补光权重。
    pub color_ambient: [f32; 4],
}

impl GpuDirectionalLight {
    /// 由已清洗的方向（指向光源）、颜色、强度与环境光补光权重构造 GPU 方向光。
    #[must_use]
    pub const fn new(
        dir_to_light: [f32; 3],
        intensity: f32,
        color: [f32; 3],
        ambient_weight: f32,
    ) -> Self {
        Self {
            dir_intensity: [dir_to_light[0], dir_to_light[1], dir_to_light[2], intensity],
            color_ambient: [color[0], color[1], color[2], ambient_weight],
        }
    }
}

/// GPU 点光源参数块（std140/std430 字节一致，32 字节，16 字节对齐）。
///
/// 对应 `unbound/lighting.slang` 中的 `PointLight`。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
pub struct GpuPointLight {
    /// `xyz` 为世界空间光源位置，`w` 为有效衰减半径。
    pub pos_radius: [f32; 4],
    /// `xyz` 为线性光色，`w` 为发光强度。
    pub color_intensity: [f32; 4],
}

impl GpuPointLight {
    /// 由已清洗参数构造 GPU 点光源。
    #[must_use]
    pub const fn from_sanitized(
        position: [f32; 3],
        range: f32,
        color: [f32; 3],
        intensity: f32,
    ) -> Self {
        Self {
            pos_radius: [position[0], position[1], position[2], range],
            color_intensity: [color[0], color[1], color[2], intensity],
        }
    }
}

/// GPU 聚光灯参数块（std140/std430 字节一致，64 字节，16 字节对齐）。
///
/// 对应 `unbound/lighting.slang` 中的 `SpotLight`。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
pub struct GpuSpotLight {
    /// `xyz` 为世界空间光源位置，`w` 为有效衰减半径。
    pub pos_radius: [f32; 4],
    /// `xyz` 为世界空间光线传播单位方向（从光源指向场景），`w` 为内锥半角余弦 `cos(inner)`。
    pub dir_inner_cos: [f32; 4],
    /// `xyz` 为线性光色，`w` 为发光强度。
    pub color_intensity: [f32; 4],
    /// `x` 为外锥半角余弦 `cos(outer)`，`y` 为预计算角度缩放 `1 / max(cos(inner) - cos(outer), 1e-4)`，
    /// `z` 为预计算角度偏移 `-cos(outer) * y`，`w` 为标志位（`1.0` 表示投射阴影，`0.0` 表示关闭）。
    pub cone_params: [f32; 4],
}

impl GpuSpotLight {
    /// 由已清洗参数构造 GPU 聚光灯，预计算 Frostbite/glTF 风格圆锥衰减缩放与偏移。
    #[must_use]
    #[expect(clippy::too_many_arguments)]
    pub fn from_sanitized(
        position: [f32; 3],
        unit_direction: [f32; 3],
        range: f32,
        color: [f32; 3],
        intensity: f32,
        inner_cone_angle_rad: f32,
        outer_cone_angle_rad: f32,
        cast_shadows: bool,
    ) -> Self {
        let outer = outer_cone_angle_rad.clamp(MIN_SPOT_CONE_ANGLE_RAD, MAX_SPOT_CONE_ANGLE_RAD);
        let inner = inner_cone_angle_rad.clamp(0.0, outer);
        let cos_inner = inner.cos();
        let cos_outer = outer.cos();
        let angle_scale = 1.0 / (cos_inner - cos_outer).max(MIN_CONE_COS_DELTA);
        let angle_offset = -cos_outer * angle_scale;
        Self {
            pos_radius: [position[0], position[1], position[2], range],
            dir_inner_cos: [
                unit_direction[0],
                unit_direction[1],
                unit_direction[2],
                cos_inner,
            ],
            color_intensity: [color[0], color[1], color[2], intensity],
            cone_params: [
                cos_outer,
                angle_scale,
                angle_offset,
                if cast_shadows { 1.0 } else { 0.0 },
            ],
        }
    }
}

/// GPU 多光源缓冲头部计数块（std140/std430 字节一致，16 字节，16 字节对齐）。
///
/// 对应 `unbound/lighting.slang` 中的 `LightBufferHeader`。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct GpuLightBufferHeader {
    /// 活跃方向光数量（`<= MAX_GPU_DIRECTIONAL_LIGHTS`）。
    pub directional_count: u32,
    /// 活跃点光源数量（`<= MAX_GPU_POINT_LIGHTS`）。
    pub point_count: u32,
    /// 活跃聚光灯数量（`<= MAX_GPU_SPOT_LIGHTS`）。
    pub spot_count: u32,
    /// 预留标志位（当前固定为 `0`）。
    pub flags: u32,
}

/// std140/std430 双兼容的固定容量 GPU 多光源缓冲（总计 6288 字节，可直接作为 UBO 或 SSBO 上传）。
///
/// 对应 `unbound/lighting.slang` 中的 `LightBuffer`。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuLightBuffer {
    /// 活跃光源计数与标志头部（偏移 0，16 字节）。
    pub header: GpuLightBufferHeader,
    /// 方向光数组（偏移 16，128 字节）。
    pub directional_lights: [GpuDirectionalLight; MAX_GPU_DIRECTIONAL_LIGHTS],
    /// 点光源数组（偏移 144，2048 字节）。
    pub point_lights: [GpuPointLight; MAX_GPU_POINT_LIGHTS],
    /// 聚光灯数组（偏移 2192，4096 字节）。
    pub spot_lights: [GpuSpotLight; MAX_GPU_SPOT_LIGHTS],
}

impl Default for GpuLightBuffer {
    fn default() -> Self {
        Self::empty()
    }
}

impl GpuLightBuffer {
    /// 构造零光源空缓冲（确定性全零，零光场景下安全退化）。
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            header: GpuLightBufferHeader {
                directional_count: 0,
                point_count: 0,
                spot_count: 0,
                flags: 0,
            },
            directional_lights: [GpuDirectionalLight {
                dir_intensity: [0.0; 4],
                color_ambient: [0.0; 4],
            }; MAX_GPU_DIRECTIONAL_LIGHTS],
            point_lights: [GpuPointLight {
                pos_radius: [0.0; 4],
                color_intensity: [0.0; 4],
            }; MAX_GPU_POINT_LIGHTS],
            spot_lights: [GpuSpotLight {
                pos_radius: [0.0; 4],
                dir_inner_cos: [0.0; 4],
                color_intensity: [0.0; 4],
                cone_params: [0.0; 4],
            }; MAX_GPU_SPOT_LIGHTS],
        }
    }

    /// 尝试追加一盏方向光；超出固定容量时返回 `false`。
    pub fn push_directional(&mut self, light: GpuDirectionalLight) -> bool {
        let idx = self.header.directional_count as usize;
        if idx >= MAX_GPU_DIRECTIONAL_LIGHTS {
            return false;
        }
        self.directional_lights[idx] = light;
        self.header.directional_count += 1;
        true
    }

    /// 尝试追加一盏点光源；超出固定容量时返回 `false`。
    pub fn push_point(&mut self, light: GpuPointLight) -> bool {
        let idx = self.header.point_count as usize;
        if idx >= MAX_GPU_POINT_LIGHTS {
            return false;
        }
        self.point_lights[idx] = light;
        self.header.point_count += 1;
        true
    }

    /// 尝试追加一盏聚光灯；超出固定容量时返回 `false`。
    pub fn push_spot(&mut self, light: GpuSpotLight) -> bool {
        let idx = self.header.spot_count as usize;
        if idx >= MAX_GPU_SPOT_LIGHTS {
            return false;
        }
        self.spot_lights[idx] = light;
        self.header.spot_count += 1;
        true
    }

    /// 返回当前活跃方向光切片。
    #[must_use]
    pub fn directional_lights(&self) -> &[GpuDirectionalLight] {
        let count = (self.header.directional_count as usize).min(MAX_GPU_DIRECTIONAL_LIGHTS);
        &self.directional_lights[..count]
    }

    /// 返回当前活跃点光源切片。
    #[must_use]
    pub fn point_lights(&self) -> &[GpuPointLight] {
        let count = (self.header.point_count as usize).min(MAX_GPU_POINT_LIGHTS);
        &self.point_lights[..count]
    }

    /// 返回当前活跃聚光灯切片。
    #[must_use]
    pub fn spot_lights(&self) -> &[GpuSpotLight] {
        let count = (self.header.spot_count as usize).min(MAX_GPU_SPOT_LIGHTS);
        &self.spot_lights[..count]
    }

    /// 返回活跃光源总数（方向光 + 点光源 + 聚光灯）。
    #[must_use]
    pub const fn total_active_lights(&self) -> usize {
        self.header.directional_count as usize
            + self.header.point_count as usize
            + self.header.spot_count as usize
    }

    /// 以只读字节切片视图导出缓冲（零拷贝上传至 Vulkan UBO/SSBO）。
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        bytemuck::bytes_of(self)
    }
}

/// CPU 侧与 `unbound/lighting.slang` 同构的平滑窗函数距离衰减参考实现。
#[inline]
#[must_use]
pub fn smooth_distance_attenuation(dist_sq: f32, radius: f32) -> f32 {
    if !dist_sq.is_finite() || dist_sq < 0.0 || !radius.is_finite() || radius <= 0.0 {
        return 0.0;
    }
    let safe_radius = radius.max(1e-4);
    let ratio_sq = dist_sq / (safe_radius * safe_radius);
    let window = (1.0 - ratio_sq * ratio_sq).clamp(0.0, 1.0);
    (window * window) / dist_sq.max(1e-4)
}

/// CPU 侧与 `unbound/lighting.slang` 同构的点光源衰减参考实现。
#[inline]
#[must_use]
pub fn point_light_attenuation(light: &GpuPointLight, world_pos: [f32; 3]) -> f32 {
    let dx = light.pos_radius[0] - world_pos[0];
    let dy = light.pos_radius[1] - world_pos[1];
    let dz = light.pos_radius[2] - world_pos[2];
    let dist_sq = dx * dx + dy * dy + dz * dz;
    smooth_distance_attenuation(dist_sq, light.pos_radius[3])
}

/// CPU 侧与 `unbound/lighting.slang` 同构的聚光灯圆锥角度衰减参考实现。
#[inline]
#[must_use]
pub fn spot_cone_attenuation(light: &GpuSpotLight, light_to_point_dir: [f32; 3]) -> f32 {
    let Some(spot_dir) = normalize_vec3([
        light.dir_inner_cos[0],
        light.dir_inner_cos[1],
        light.dir_inner_cos[2],
    ]) else {
        return 0.0;
    };
    let cd = spot_dir[0] * light_to_point_dir[0]
        + spot_dir[1] * light_to_point_dir[1]
        + spot_dir[2] * light_to_point_dir[2];
    let t = (cd * light.cone_params[1] + light.cone_params[2]).clamp(0.0, 1.0);
    t * t
}

/// CPU 侧与 `unbound/lighting.slang` 同构的聚光灯综合衰减（距离窗 × 圆锥衰减）参考实现。
#[inline]
#[must_use]
pub fn spot_light_attenuation(light: &GpuSpotLight, world_pos: [f32; 3]) -> f32 {
    let dx = world_pos[0] - light.pos_radius[0];
    let dy = world_pos[1] - light.pos_radius[1];
    let dz = world_pos[2] - light.pos_radius[2];
    let dist_sq = dx * dx + dy * dy + dz * dz;
    let dist_atten = smooth_distance_attenuation(dist_sq, light.pos_radius[3]);
    if dist_atten <= 0.0 {
        return 0.0;
    }
    let Some(light_to_point_dir) = normalize_vec3([dx, dy, dz]) else {
        return dist_atten;
    };
    dist_atten * spot_cone_attenuation(light, light_to_point_dir)
}

#[inline]
fn vec3_is_finite(v: [f32; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn color_is_valid(c: [f32; 3]) -> bool {
    c[0].is_finite()
        && c[1].is_finite()
        && c[2].is_finite()
        && c[0] >= 0.0
        && c[1] >= 0.0
        && c[2] >= 0.0
}

#[inline]
fn normalize_vec3(v: [f32; 3]) -> Option<[f32; 3]> {
    if !vec3_is_finite(v) {
        return None;
    }
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if !len_sq.is_finite() || len_sq <= MIN_LIGHT_DIRECTION_LEN_SQ {
        return None;
    }
    let inv_len = len_sq.sqrt().recip();
    let out = [v[0] * inv_len, v[1] * inv_len, v[2] * inv_len];
    if vec3_is_finite(out) { Some(out) } else { None }
}
