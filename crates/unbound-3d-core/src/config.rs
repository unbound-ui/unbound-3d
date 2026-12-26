//! 渲染画质档位、调试着色模式、光栅化状态、光照环境源与相机状态配置。

use serde::{Deserialize, Serialize};

use crate::geometry::canonicalize_f32;
use crate::render_layer::RenderLayerMask;

/// 引擎画质档位（控制单向主光 PCF 阴影开关、阴影分辨率与抗锯齿配置）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RenderQualityTier {
    /// 交互预览档：关闭阴影贴图与 4x MSAA，优先交互帧率。
    Preview,
    /// 棚拍标准档（默认）：1024² 主光 PCF 阴影 + 4x MSAA + 1.0 渲染缩放。
    #[default]
    Studio,
    /// 高精度审阅档：2048² 主光 PCF 阴影 + 4x MSAA + 1.0 渲染缩放。
    Ultra,
}

/// 主光单向阴影贴图参数配置。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowSettings {
    /// 是否启用单向主光阴影贴图。
    pub enabled: bool,
    /// 阴影贴图边长像素（关闭时为 `0`）。
    pub resolution: u32,
    /// PCF 滤波采样半径（纹素单位）。
    pub pcf_radius: f32,
    /// 深度偏移防阴影痤疮系数。
    pub depth_bias: f32,
}

impl RenderQualityTier {
    /// 返回当前画质档位对应的主光阴影贴图参数。
    #[must_use]
    pub const fn shadow_settings(self) -> ShadowSettings {
        match self {
            Self::Preview => ShadowSettings {
                enabled: false,
                resolution: 0,
                pcf_radius: 0.0,
                depth_bias: 0.0,
            },
            Self::Studio => ShadowSettings {
                enabled: true,
                resolution: 1024,
                pcf_radius: 1.5,
                depth_bias: 0.0015,
            },
            Self::Ultra => ShadowSettings {
                enabled: true,
                resolution: 2048,
                pcf_radius: 2.0,
                depth_bias: 0.001,
            },
        }
    }

    /// 返回当前画质档位建议的 MSAA 采样数。
    #[must_use]
    pub const fn msaa_samples(self) -> u32 {
        match self {
            Self::Preview => 1,
            Self::Studio | Self::Ultra => 4,
        }
    }

    /// 返回当前画质档位默认的动态渲染缩放比例。
    #[must_use]
    pub const fn render_scale(self) -> f32 {
        match self {
            Self::Preview => 0.75,
            Self::Studio | Self::Ultra => 1.0,
        }
    }
}

/// 调试与预览着色模式（覆盖全套 11 种诊断模式与单槽 `MatCap` 兼容）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DebugShadingMode {
    /// 完整 Metallic-Roughness PBR + IBL + 主光阴影。
    #[default]
    SolidLit,
    /// 纯线框渲染。
    Wireframe,
    /// 世界空间法线可视化（`N * 0.5 + 0.5`）。
    Normals,
    /// 顶点点云可视化。
    PointCloud,
    /// 屏幕导数平直刻面着色。
    Faceted,
    /// 实体光照叠加线框。
    SolidWithWireframe,
    /// UV 棋盘格拉伸诊断着色。
    UvChecker,
    /// 切线向量与手性可视化。
    Tangent,
    /// 原始顶点色直出。
    VertexColor,
    /// 线性化深度缓冲可视化。
    Depth,
    /// 叠加混合过度绘制热力图可视化。
    Overdraw,
    /// 单槽球面环境映射（MatCap）兼容模式。
    MatCap,
}

impl DebugShadingMode {
    /// 全部受支持的调试着色模式枚举列表（共 12 项：11 种诊断模式 + `MatCap`）。
    pub const ALL: [Self; 12] = [
        Self::SolidLit,
        Self::Wireframe,
        Self::Normals,
        Self::PointCloud,
        Self::Faceted,
        Self::SolidWithWireframe,
        Self::UvChecker,
        Self::Tangent,
        Self::VertexColor,
        Self::Depth,
        Self::Overdraw,
        Self::MatCap,
    ];

    /// 返回与着色器 Uniform 约定的模式编号。
    #[must_use]
    pub const fn shader_mode_id(self) -> u32 {
        match self {
            Self::SolidLit => 0,
            Self::Wireframe => 1,
            Self::Normals => 2,
            Self::PointCloud => 3,
            Self::Faceted => 4,
            Self::SolidWithWireframe => 5,
            Self::UvChecker => 6,
            Self::Tangent => 7,
            Self::VertexColor => 8,
            Self::Depth => 9,
            Self::Overdraw => 10,
            Self::MatCap => 11,
        }
    }
}

/// 动态面剔除模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CullMode {
    /// 不剔除（双面绘制）。
    None,
    /// 剔除正面。
    Front,
    /// 剔除背面（默认）。
    #[default]
    Back,
}

/// 三角形正面绕序约定。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum FrontFace {
    /// 逆时针为正面（默认，符合右手坐标系约定）。
    #[default]
    CounterClockwise,
    /// 顺时针为正面。
    Clockwise,
}

/// IBL 环境光来源（首期内置程序化棚拍环境，预留外部环境贴图注入扩展口）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EnvironmentSource {
    /// 程序化棚拍三点柔光箱环境（无需外部贴图即可开箱使用）。
    ProceduralStudio {
        /// 环境光整体亮度倍率。
        intensity: f32,
        /// 绕世界上轴旋转角度（弧度）。
        rotation_rad: f32,
    },
    /// 预留外部预滤波 Cubemap 环境源（供 v1.1+ HDRI/Cubemap 注入）。
    ExternalCubemap {
        /// 外部 Cubemap 纹理槽位标识。
        cubemap_id: u32,
        /// 环境光整体亮度倍率。
        intensity: f32,
        /// 绕世界上轴旋转角度（弧度）。
        rotation_rad: f32,
    },
}

impl Default for EnvironmentSource {
    fn default() -> Self {
        Self::ProceduralStudio {
            intensity: 1.0,
            rotation_rad: 0.0,
        }
    }
}

/// 场景光照与曝光配置。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightingConfig {
    /// 主方向光指向光源的世界空间方向向量。
    pub key_light_direction: [f32; 3],
    /// 主方向光线性 RGB 颜色。
    pub key_light_color: [f32; 3],
    /// 主方向光强度倍率。
    pub key_light_intensity: f32,
    /// 环境 IBL 来源。
    pub environment: EnvironmentSource,
    /// 线性 HDR 色调映射前的曝光系数。
    pub exposure: f32,
}

impl Default for LightingConfig {
    fn default() -> Self {
        Self {
            key_light_direction: [0.55, 0.78, 0.55],
            key_light_color: [1.0, 0.99, 0.97],
            key_light_intensity: 2.2,
            environment: EnvironmentSource::default(),
            exposure: 1.0,
        }
    }
}

/// 相机投影模式。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum CameraProjection {
    /// 透视投影（垂直视场角，弧度）。
    Perspective {
        /// 垂直视场角（弧度）。
        fov_y_rad: f32,
    },
    /// 正交投影（视锥半高度，世界单位）。
    Orthographic {
        /// 正交视锥半高度。
        half_height: f32,
    },
}

impl Default for CameraProjection {
    fn default() -> Self {
        Self::Perspective {
            fov_y_rad: core::f32::consts::FRAC_PI_4,
        }
    }
}

/// 渲染内核消费的纯数据相机状态快照。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CameraState {
    /// 相机世界空间位置。
    pub position: [f32; 3],
    /// 相机注视目标点。
    pub target: [f32; 3],
    /// 世界上轴方向。
    pub up: [f32; 3],
    /// 近裁剪面距离。
    pub near: f32,
    /// 远裁剪面距离。
    pub far: f32,
    /// 透视或正交投影参数。
    pub projection: CameraProjection,
}

impl Default for CameraState {
    fn default() -> Self {
        Self {
            position: [0.0, 1.5, 4.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            near: 0.05,
            far: 1000.0,
            projection: CameraProjection::default(),
        }
    }
}

impl CameraState {
    /// 返回从相机位置指向目标点的单位前向向量（退化时回落 `-Z`）。
    #[must_use]
    pub fn forward(&self) -> [f32; 3] {
        let dx = self.target[0] - self.position[0];
        let dy = self.target[1] - self.position[1];
        let dz = self.target[2] - self.position[2];
        let len_sq = dx * dx + dy * dy + dz * dz;
        if !len_sq.is_finite() || len_sq <= 1e-12 {
            return [0.0, 0.0, -1.0];
        }
        let inv = len_sq.sqrt().recip();
        [dx * inv, dy * inv, dz * inv]
    }
}

/// R2 屏幕空间环境光遮蔽（GTAO）画风中立配置。
///
/// 复用 `DepthNormalPrepass` 产出的深度与世界法线，支持按 64 位 [`RenderLayerMask`] 开关；
/// 所有标量与采样计数均提供确定性消毒与向后兼容反序列化。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GtaoConfig {
    /// 是否启用 GTAO 屏幕空间环境光遮蔽（默认 `false`，保持 R1 零开销基线）。
    pub enabled: bool,
    /// 参与 GTAO 采样的 64 位渲染层掩码（默认 [`RenderLayerMask::ALL`]）。
    pub layer_mask: RenderLayerMask,
    /// 是否在半分辨率下执行 GTAO 计算以降低带宽（默认 `true`）。
    pub half_res: bool,
    /// 视图空间采样半球半径（世界单位，合法范围 `[0.05, 10.0]`，默认 `0.5`）。
    pub radius: f32,
    /// 水平地平线采样切片数（合法范围 `[1, 8]`，默认 `3`）。
    pub slice_count: u32,
    /// 每条切片单侧步进数（合法范围 `[1, 8]`，默认 `3`）。
    pub steps_per_slice: u32,
    /// 距离衰减系数（合法范围 `[0.05, 1.0]`，默认 `0.6`）。
    pub falloff: f32,
    /// 环境光遮蔽强度倍率（合法范围 `[0.0, 4.0]`，默认 `1.0`）。
    pub intensity: f32,
    /// 是否启用深度/法线感知双边降噪（默认 `true`）。
    pub bilateral_blur_enabled: bool,
}

impl Default for GtaoConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            layer_mask: RenderLayerMask::ALL,
            half_res: true,
            radius: 0.5,
            slice_count: 3,
            steps_per_slice: 3,
            falloff: 0.6,
            intensity: 1.0,
            bilateral_blur_enabled: true,
        }
    }
}

impl GtaoConfig {
    /// 校验全部 GTAO 标量与采样计数是否有限且位于合法区间。
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.radius.is_finite()
            && (0.05..=10.0).contains(&self.radius)
            && (1..=8).contains(&self.slice_count)
            && (1..=8).contains(&self.steps_per_slice)
            && self.falloff.is_finite()
            && (0.05..=1.0).contains(&self.falloff)
            && self.intensity.is_finite()
            && (0.0..=4.0).contains(&self.intensity)
    }

    /// 确定性消毒全部 GTAO 参数（非有限值回退默认值，规范化 `-0.0` 并钳制到合法区间）。
    #[must_use]
    pub fn sanitized(self) -> Self {
        let defaults = Self::default();
        Self {
            enabled: self.enabled,
            layer_mask: self.layer_mask,
            half_res: self.half_res,
            radius: sanitize_clamped(self.radius, 0.05, 10.0, defaults.radius),
            slice_count: self.slice_count.clamp(1, 8),
            steps_per_slice: self.steps_per_slice.clamp(1, 8),
            falloff: sanitize_clamped(self.falloff, 0.05, 1.0, defaults.falloff),
            intensity: sanitize_clamped(self.intensity, 0.0, 4.0, defaults.intensity),
            bilateral_blur_enabled: self.bilateral_blur_enabled,
        }
    }
}

/// R2 距离与指数高度雾画风中立配置。
///
/// 不透明几何体由 `HeightFogPart` 统一叠雾，天空背景像素仅按 `sky_horizon_blend` 做地平线柔化；
/// 半透明片元在自身前向着色末段复用同一高度雾积分参数。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HeightFogConfig {
    /// 是否启用距离与指数高度雾（默认 `false`）。
    pub enabled: bool,
    /// 雾效基础线性 RGB 颜色（各分量有限且 `>= 0.0`，默认 `[0.65, 0.75, 0.88]`）。
    pub fog_color: [f32; 3],
    /// 基础雾密度系数（合法范围 `[0.0, 10.0]`，默认 `0.02`）。
    pub density: f32,
    /// 高度指数衰减系数（合法范围 `[0.0, 10.0]`，默认 `0.15`）。
    pub height_falloff: f32,
    /// 雾层基准世界高度（有限浮点，默认 `0.0`）。
    pub base_height: f32,
    /// 雾效起始距离（世界单位，有限且 `>= 0.0`，默认 `5.0`）。
    pub start_distance: f32,
    /// 雾效最大不透明度上限（合法范围 `[0.0, 1.0]`，默认 `1.0`）。
    pub max_opacity: f32,
    /// 朝向主光源方向散射（inscattering）线性 RGB 颜色（各分量有限且 `>= 0.0`，默认 `[1.0, 0.92, 0.8]`）。
    pub inscattering_color: [f32; 3],
    /// 方向散射锐度指数（合法范围 `[1.0, 64.0]`，默认 `8.0`）。
    pub inscattering_exponent: f32,
    /// 天空地平线柔化混合强度（合法范围 `[0.0, 1.0]`，默认 `0.5`）。
    pub sky_horizon_blend: f32,
    /// 应用高度雾的 64 位渲染层掩码（默认 [`RenderLayerMask::ALL`]）。
    pub layer_mask: RenderLayerMask,
}

impl Default for HeightFogConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            fog_color: [0.65, 0.75, 0.88],
            density: 0.02,
            height_falloff: 0.15,
            base_height: 0.0,
            start_distance: 5.0,
            max_opacity: 1.0,
            inscattering_color: [1.0, 0.92, 0.8],
            inscattering_exponent: 8.0,
            sky_horizon_blend: 0.5,
            layer_mask: RenderLayerMask::ALL,
        }
    }
}

impl HeightFogConfig {
    /// 校验全部高度雾颜色、密度与高度参数是否有限且位于物理合法区间。
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.fog_color.iter().all(|c| c.is_finite() && *c >= 0.0)
            && self.density.is_finite()
            && (0.0..=10.0).contains(&self.density)
            && self.height_falloff.is_finite()
            && (0.0..=10.0).contains(&self.height_falloff)
            && self.base_height.is_finite()
            && self.start_distance.is_finite()
            && self.start_distance >= 0.0
            && self.max_opacity.is_finite()
            && (0.0..=1.0).contains(&self.max_opacity)
            && self
                .inscattering_color
                .iter()
                .all(|c| c.is_finite() && *c >= 0.0)
            && self.inscattering_exponent.is_finite()
            && (1.0..=64.0).contains(&self.inscattering_exponent)
            && self.sky_horizon_blend.is_finite()
            && (0.0..=1.0).contains(&self.sky_horizon_blend)
    }

    /// 确定性消毒全部高度雾参数（非有限值回退默认值，规范化 `-0.0` 并钳制到合法区间）。
    #[must_use]
    pub fn sanitized(self) -> Self {
        let defaults = Self::default();
        Self {
            enabled: self.enabled,
            fog_color: sanitize_rgb_non_negative(self.fog_color, defaults.fog_color),
            density: sanitize_clamped(self.density, 0.0, 10.0, defaults.density),
            height_falloff: sanitize_clamped(
                self.height_falloff,
                0.0,
                10.0,
                defaults.height_falloff,
            ),
            base_height: sanitize_finite(self.base_height, defaults.base_height),
            start_distance: sanitize_non_negative(self.start_distance, defaults.start_distance),
            max_opacity: sanitize_clamped(self.max_opacity, 0.0, 1.0, defaults.max_opacity),
            inscattering_color: sanitize_rgb_non_negative(
                self.inscattering_color,
                defaults.inscattering_color,
            ),
            inscattering_exponent: sanitize_clamped(
                self.inscattering_exponent,
                1.0,
                64.0,
                defaults.inscattering_exponent,
            ),
            sky_horizon_blend: sanitize_clamped(
                self.sky_horizon_blend,
                0.0,
                1.0,
                defaults.sky_horizon_blend,
            ),
            layer_mask: self.layer_mask,
        }
    }
}

/// 抗锯齿模式枚举（涵盖后处理 LDR FXAA/SMAA 与线性 HDR 空间 TAA，二者严格互斥）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum AntiAliasingMode {
    /// 关闭抗锯齿（零开销直通，不分配额外瞬态画布）。
    #[default]
    #[serde(alias = "None")]
    Off,
    /// 单 Pass LDR FXAA 抗锯齿（严禁覆写出口 Alpha）。
    Fxaa,
    /// 三 Pass LDR SMAA 形态学抗锯齿（内置解析/静态 LUT，零外部纹理文件依赖）。
    Smaa,
    /// 线性 HDR 空间 TAA 时序抗锯齿（启用时自动跳过后置 FXAA/SMAA）。
    Taa,
}

impl AntiAliasingMode {
    /// 语义别名：等同于 [`Self::Off`]（关闭抗锯齿）。
    pub const NONE: Self = Self::Off;

    /// 判断当前模式是否为线性 HDR 空间时序抗锯齿（[`Self::Taa`]）。
    #[inline]
    #[must_use]
    pub const fn is_taa(self) -> bool {
        matches!(self, Self::Taa)
    }

    /// 判断当前模式是否需要在 Tonemap 之后执行后置 LDR 抗锯齿（`Fxaa` / `Smaa`）。
    ///
    /// 当模式为 [`Self::Off`] 或 [`Self::Taa`] 时返回 `false`，确保 TAA 与 FXAA/SMAA 严格互斥。
    #[inline]
    #[must_use]
    pub const fn uses_ldr_post_aa(self) -> bool {
        matches!(self, Self::Fxaa | Self::Smaa)
    }
}

/// R2 后处理抗锯齿画风中立配置。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AntiAliasingConfig {
    /// 当前启用的后处理抗锯齿模式（默认 [`AntiAliasingMode::Off`]）。
    pub mode: AntiAliasingMode,
    /// FXAA 亚像素平滑质量系数（合法范围 `[0.0, 1.0]`，默认 `0.75`）。
    pub fxaa_subpixel_quality: f32,
    /// SMAA 边缘检测亮度阈值（合法范围 `[0.01, 0.5]`，默认 `0.1`）。
    pub smaa_edge_threshold: f32,
}

impl Default for AntiAliasingConfig {
    fn default() -> Self {
        Self {
            mode: AntiAliasingMode::Off,
            fxaa_subpixel_quality: 0.75,
            smaa_edge_threshold: 0.1,
        }
    }
}

impl AntiAliasingConfig {
    /// 判断当前是否启用了任意非 `Off` 的抗锯齿模式。
    #[inline]
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        !matches!(self.mode, AntiAliasingMode::Off)
    }

    /// 判断当前是否启用了线性 HDR 空间 TAA 时序抗锯齿。
    #[inline]
    #[must_use]
    pub const fn uses_taa(&self) -> bool {
        self.mode.is_taa()
    }

    /// 判断当前是否需要在 Tonemap 之后执行后置 LDR 抗锯齿（`Fxaa` / `Smaa`）。
    #[inline]
    #[must_use]
    pub const fn uses_ldr_post_aa(&self) -> bool {
        self.mode.uses_ldr_post_aa()
    }

    /// 校验全部抗锯齿标量参数是否有限且位于合法区间。
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.fxaa_subpixel_quality.is_finite()
            && (0.0..=1.0).contains(&self.fxaa_subpixel_quality)
            && self.smaa_edge_threshold.is_finite()
            && (0.01..=0.5).contains(&self.smaa_edge_threshold)
    }

    /// 确定性消毒全部抗锯齿参数（非有限值回退默认值，规范化 `-0.0` 并钳制到合法区间）。
    #[must_use]
    pub fn sanitized(self) -> Self {
        let defaults = Self::default();
        Self {
            mode: self.mode,
            fxaa_subpixel_quality: sanitize_clamped(
                self.fxaa_subpixel_quality,
                0.0,
                1.0,
                defaults.fxaa_subpixel_quality,
            ),
            smaa_edge_threshold: sanitize_clamped(
                self.smaa_edge_threshold,
                0.01,
                0.5,
                defaults.smaa_edge_threshold,
            ),
        }
    }
}

#[inline]
fn sanitize_clamped(v: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        canonicalize_f32(v.clamp(min, max))
    } else {
        canonicalize_f32(fallback)
    }
}

#[inline]
fn sanitize_non_negative(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        canonicalize_f32(v.max(0.0))
    } else {
        canonicalize_f32(fallback)
    }
}

#[inline]
fn sanitize_finite(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        canonicalize_f32(v)
    } else {
        canonicalize_f32(fallback)
    }
}

#[inline]
fn sanitize_rgb_non_negative(rgb: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    [
        sanitize_non_negative(rgb[0], fallback[0]),
        sanitize_non_negative(rgb[1], fallback[1]),
        sanitize_non_negative(rgb[2], fallback[2]),
    ]
}

#[cfg(test)]
mod tests {
    use super::{AntiAliasingConfig, AntiAliasingMode, GtaoConfig, HeightFogConfig};
    use crate::render_layer::RenderLayerMask;

    #[test]
    fn gtao_config_sanitizes_extremes_and_deserializes_with_defaults() {
        let default_cfg = GtaoConfig::default();
        assert!(default_cfg.is_valid());
        assert!(!default_cfg.enabled);
        assert_eq!(default_cfg.layer_mask, RenderLayerMask::ALL);

        let dirty = GtaoConfig {
            enabled: true,
            layer_mask: RenderLayerMask::layer(2),
            half_res: false,
            radius: f32::NAN,
            slice_count: 0,
            steps_per_slice: 99,
            falloff: -0.5,
            intensity: f32::INFINITY,
            bilateral_blur_enabled: true,
        };
        assert!(!dirty.is_valid());
        let clean = dirty.sanitized();
        assert!(clean.is_valid());
        assert_eq!(clean.radius, default_cfg.radius);
        assert_eq!(clean.slice_count, 1);
        assert_eq!(clean.steps_per_slice, 8);
        assert_eq!(clean.falloff, 0.05);
        assert_eq!(clean.intensity, default_cfg.intensity);
        assert_eq!(clean.sanitized(), clean);

        let partial: GtaoConfig =
            serde_json::from_str(r#"{"enabled":true}"#).expect("partial json");
        assert!(partial.enabled);
        assert_eq!(partial.radius, default_cfg.radius);
        assert_eq!(partial.slice_count, default_cfg.slice_count);
    }

    #[test]
    fn height_fog_config_sanitizes_extremes_and_deserializes_with_defaults() {
        let default_cfg = HeightFogConfig::default();
        assert!(default_cfg.is_valid());
        assert!(!default_cfg.enabled);

        let dirty = HeightFogConfig {
            enabled: true,
            fog_color: [-1.0, f32::NAN, -0.0],
            density: 100.0,
            height_falloff: f32::NEG_INFINITY,
            base_height: f32::INFINITY,
            start_distance: -5.0,
            max_opacity: 2.0,
            inscattering_color: [f32::NAN, -0.2, 1.5],
            inscattering_exponent: 0.2,
            sky_horizon_blend: f32::NAN,
            layer_mask: RenderLayerMask::DEFAULT,
        };
        assert!(!dirty.is_valid());
        let clean = dirty.sanitized();
        assert!(clean.is_valid());
        assert_eq!(clean.fog_color[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(clean.fog_color[1], default_cfg.fog_color[1]);
        assert_eq!(clean.fog_color[2].to_bits(), 0.0_f32.to_bits());
        assert_eq!(clean.density, 10.0);
        assert_eq!(clean.height_falloff, default_cfg.height_falloff);
        assert_eq!(clean.base_height, default_cfg.base_height);
        assert_eq!(clean.start_distance.to_bits(), 0.0_f32.to_bits());
        assert_eq!(clean.max_opacity, 1.0);
        assert_eq!(
            clean.inscattering_color[0],
            default_cfg.inscattering_color[0]
        );
        assert_eq!(clean.inscattering_color[1].to_bits(), 0.0_f32.to_bits());
        assert_eq!(clean.inscattering_color[2], 1.5);
        assert_eq!(clean.inscattering_exponent, 1.0);
        assert_eq!(clean.sky_horizon_blend, default_cfg.sky_horizon_blend);
        assert_eq!(clean.sanitized(), clean);

        let partial: HeightFogConfig =
            serde_json::from_str(r#"{"enabled":true,"density":0.05}"#).expect("partial json");
        assert!(partial.enabled);
        assert_eq!(partial.density, 0.05);
        assert_eq!(partial.fog_color, default_cfg.fog_color);
    }

    #[test]
    fn anti_aliasing_config_sanitizes_extremes_and_roundtrips_serde() {
        let default_cfg = AntiAliasingConfig::default();
        assert!(default_cfg.is_valid());
        assert!(!default_cfg.is_enabled());
        assert_eq!(default_cfg.mode, AntiAliasingMode::Off);

        let dirty = AntiAliasingConfig {
            mode: AntiAliasingMode::Smaa,
            fxaa_subpixel_quality: f32::NAN,
            smaa_edge_threshold: 0.0,
        };
        assert!(!dirty.is_valid());
        assert!(dirty.is_enabled());
        let clean = dirty.sanitized();
        assert!(clean.is_valid());
        assert_eq!(
            clean.fxaa_subpixel_quality,
            default_cfg.fxaa_subpixel_quality
        );
        assert_eq!(clean.smaa_edge_threshold, 0.01);

        let json = serde_json::to_string(&clean).expect("serialize aa config");
        let decoded: AntiAliasingConfig =
            serde_json::from_str(&json).expect("deserialize aa config");
        assert_eq!(decoded, clean);

        let partial: AntiAliasingConfig =
            serde_json::from_str(r#"{"mode":"Fxaa"}"#).expect("partial aa json");
        assert_eq!(partial.mode, AntiAliasingMode::Fxaa);
        assert!(partial.uses_ldr_post_aa());
        assert!(!partial.uses_taa());
        assert_eq!(
            partial.fxaa_subpixel_quality,
            default_cfg.fxaa_subpixel_quality
        );

        let taa_cfg: AntiAliasingConfig =
            serde_json::from_str(r#"{"mode":"Taa"}"#).expect("taa aa json");
        assert_eq!(taa_cfg.mode, AntiAliasingMode::Taa);
        assert!(taa_cfg.is_enabled());
        assert!(taa_cfg.uses_taa());
        assert!(!taa_cfg.uses_ldr_post_aa());

        let none_alias: AntiAliasingConfig =
            serde_json::from_str(r#"{"mode":"None"}"#).expect("none alias aa json");
        assert_eq!(none_alias.mode, AntiAliasingMode::Off);
        assert_eq!(AntiAliasingMode::NONE, AntiAliasingMode::Off);
    }
}
