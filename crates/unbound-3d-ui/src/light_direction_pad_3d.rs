//! 独立 3D 主光半球方向板与 PBR 光照/材质辅助调节面板（`LightDirectionPad3D`）。
//!
//! 直接绑定 `unbound-3d-core` 的 [`LightingConfig`] 与 [`Viewport3DDisplaySettings`]：
//! - 2D 虚拟半球拖拽板实时调节主方向光方向向量；
//! - 曝光（Exposure）、IBL 环境光旋转（Env Rotation）与环境光强度（Env Intensity）滑条；
//! - 可选 PBR 材质调试覆盖（Roughness / Metallic）与线框透明度/配色色板。

use accesskit::Role;
use unbound_3d_core::{EnvironmentSource, LightingConfig};
use unbound_a11y::A11yNode;
use unbound_gpu::data::{GpuPayload, GpuPrimitiveInstance, PrimType, SubElement};
use unbound_input::{CursorKind, HitRegion, Shape};
use unbound_math::{Rect, Vec2};
use unbound_text::{GlyphQuad, SpanColor};
use unbound_theme::Token;
use unbound_widgets::CONTROL_LAYER;
use unbound_widgets::primitive::{
    arc_stroke, glyphs_with_opacity, instance, outlined, polyline_stroke, surface, surface_colored,
};
use unbound_widgets::{ColorSwatchDesc, ControlState, SliderDesc, SurfaceChrome, WidgetOutput};

use crate::state::Viewport3DDisplaySettings;
use crate::viewport_3d::{VIEWPORT_3D_DEFAULT_Z, Viewport3DEvent};

/// 光照方向板面板默认宽度（逻辑像素）。
pub const LIGHT_PAD_3D_DEFAULT_WIDTH: f32 = 280.0;

/// 虚拟半球拖拽板默认直径（逻辑像素）。
pub const LIGHT_PAD_3D_DEFAULT_PAD_SIZE: f32 = 136.0;

/// 光照方向板默认绘制顺序键。
pub const LIGHT_PAD_3D_DEFAULT_Z: u16 = VIEWPORT_3D_DEFAULT_Z + 12;

/// 半球映射允许的最小朝向分量，防止光线完全退化至零向量。
pub const LIGHT_PAD_MIN_Z_COMPONENT: f32 = 0.05;

/// PBR 粗糙度滑条下限。
pub const LIGHT_PAD_MIN_ROUGHNESS: f32 = 0.04;

/// PBR 粗糙度滑条上限。
pub const LIGHT_PAD_MAX_ROUGHNESS: f32 = 1.0;

/// HDR 曝光滑条下限。
pub const LIGHT_PAD_MIN_EXPOSURE: f32 = 0.1;

/// HDR 曝光滑条上限。
pub const LIGHT_PAD_MAX_EXPOSURE: f32 = 4.0;

/// IBL 环境光强度滑条上限。
pub const LIGHT_PAD_MAX_ENV_INTENSITY: f32 = 3.0;

/// 主方向光强度滑条下限。
pub const LIGHT_PAD_MIN_KEY_LIGHT_INTENSITY: f32 = 0.0;

/// 主方向光强度滑条上限。
pub const LIGHT_PAD_MAX_KEY_LIGHT_INTENSITY: f32 = 10.0;

/// 5 套预设主方向光颜色色板（线性 RGB）。
pub const KEY_LIGHT_COLOR_SWATCHES: [[f32; 3]; 5] = [
    [1.00, 0.96, 0.90], // Warm White
    [1.00, 1.00, 1.00], // Neutral White
    [0.92, 0.96, 1.00], // Daylight Cool
    [0.72, 0.84, 1.00], // Sky Blue
    [1.00, 0.78, 0.48], // Golden Hour
];

/// 6 套预设线框高亮颜色色板（线性 RGBA）。
pub const WIREFRAME_COLOR_SWATCHES: [[f32; 4]; 6] = [
    [0.10, 0.85, 0.95, 1.0], // Cyan
    [0.98, 0.98, 0.98, 1.0], // White
    [0.98, 0.72, 0.22, 1.0], // Amber
    [0.32, 0.92, 0.48, 1.0], // Emerald
    [0.95, 0.34, 0.56, 1.0], // Rose
    [0.12, 0.14, 0.18, 1.0], // Charcoal
];

const PANEL_PADDING: f32 = 12.0;
const PANEL_RADIUS: f32 = 8.0;
const CONTROL_RADIUS: f32 = 4.0;
const HEADER_HEIGHT: f32 = 18.0;
const TRACK_HEIGHT: f32 = 4.0;
const THUMB_DIAMETER: f32 = 10.0;
const LIGHT_HANDLE_RADIUS: f32 = 6.0;
const SECTION_GAP: f32 = 10.0;
const SLIDER_ROW_HEIGHT: f32 = 28.0;
const SWATCH_ROW_HEIGHT: f32 = 22.0;
const ACTION_ROW_HEIGHT: f32 = 22.0;
const ITEM_GAP: f32 = 6.0;

/// [`LightDirectionPad3DDesc`] 的可自定义英文展示文案。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LightDirectionPad3DLabels<'a> {
    /// 面板标题。
    pub title: &'a str,
    /// HDR 曝光滑条标签。
    pub exposure: &'a str,
    /// IBL 环境光旋转滑条标签。
    pub env_rotation: &'a str,
    /// IBL 环境光强度滑条标签。
    pub env_intensity: &'a str,
    /// 粗糙度调试滑条标签。
    pub roughness: &'a str,
    /// 金属度调试滑条标签。
    pub metallic: &'a str,
    /// 线框透明度滑条标签。
    pub wireframe_opacity: &'a str,
    /// 线框配色色板标签。
    pub wireframe_color: &'a str,
    /// 主方向光强度滑条标签。
    pub key_light_intensity: &'a str,
    /// 主方向光颜色色板标签。
    pub key_light_color: &'a str,
    /// 主方向光方位角降级滑条标签。
    pub azimuth: &'a str,
    /// 主方向光仰角降级滑条标签。
    pub elevation: &'a str,
    /// 清除材质覆盖回原生材质按钮标签。
    pub clear_override: &'a str,
    /// 材质处于覆盖态的角标提示文案。
    pub overridden_badge: &'a str,
    /// 重置光照为默认值按钮标签。
    pub reset_lighting: &'a str,
    /// 重置材质覆盖为原生材质按钮标签。
    pub reset_material: &'a str,
    /// 原生材质占位文案。
    pub native_value: &'a str,
    /// 角度单位后缀。
    pub unit_deg: &'a str,
}

impl Default for LightDirectionPad3DLabels<'static> {
    fn default() -> Self {
        Self {
            title: "Light & Environment",
            exposure: "Exposure",
            env_rotation: "IBL Rotation",
            env_intensity: "IBL Intensity",
            roughness: "Roughness",
            metallic: "Metallic",
            wireframe_opacity: "Wireframe Opacity",
            wireframe_color: "Wireframe Color",
            key_light_intensity: "Key Light Intensity",
            key_light_color: "Key Light Color",
            azimuth: "Azimuth",
            elevation: "Elevation",
            clear_override: "Clear",
            overridden_badge: "Override",
            reset_lighting: "Reset Light",
            reset_material: "Native Mat",
            native_value: "Native",
            unit_deg: "deg",
        }
    }
}

/// [`LightDirectionPad3DDesc`] 的可交互子部件标识。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LightDirectionPadPart {
    /// 2D 虚拟半球主光方向拖拽板。
    HemispherePad,
    /// HDR 曝光滑条轨道（`0.1..=4.0`）。
    ExposureTrack,
    /// IBL 环境光旋转滑条轨道（`0..=2π`）。
    EnvRotationTrack,
    /// IBL 环境光强度滑条轨道（`0.0..=3.0`）。
    EnvIntensityTrack,
    /// 可选材质粗糙度滑条轨道（`0.04..=1.0`）。
    RoughnessTrack,
    /// 可选材质金属度滑条轨道（`0.0..=1.0`）。
    MetallicTrack,
    /// 线框透明度滑条轨道（`0.0..=1.0`）。
    WireframeOpacityTrack,
    /// 6 套预设线框配色色板（`0..6`）。
    WireframeSwatch(u8),
    /// 清除粗糙度覆盖回原生材质按钮（偏移 `14`）。
    ClearRoughness,
    /// 清除金属度覆盖回原生材质按钮（偏移 `15`）。
    ClearMetallic,
    /// 重置光照参数为默认按钮（偏移 `16`）。
    ResetLighting,
    /// 清除全部材质覆盖按钮（偏移 `17`）。
    ResetMaterial,
    /// 主方向光方位角降级滑条（偏移 `18`）。
    AzimuthTrack,
    /// 主方向光仰角降级滑条（偏移 `19`）。
    ElevationTrack,
    /// 主方向光强度滑条（偏移 `20`）。
    KeyLightIntensityTrack,
    /// 5 套预设主方向光颜色色板（`0..5`，偏移 `21..=25`）。
    KeyLightColorSwatch(u8),
}

impl LightDirectionPadPart {
    /// 返回确定性子节点偏移量（保留既有 `1..=13`，新增 `14..=25`）。
    #[must_use]
    pub const fn sub_id_offset(self) -> u64 {
        match self {
            Self::HemispherePad => 1,
            Self::ExposureTrack => 2,
            Self::EnvRotationTrack => 3,
            Self::EnvIntensityTrack => 4,
            Self::RoughnessTrack => 5,
            Self::MetallicTrack => 6,
            Self::WireframeOpacityTrack => 7,
            Self::WireframeSwatch(idx) if idx < 6 => 8 + idx as u64,
            Self::WireframeSwatch(_) => 8,
            Self::ClearRoughness => 14,
            Self::ClearMetallic => 15,
            Self::ResetLighting => 16,
            Self::ResetMaterial => 17,
            Self::AzimuthTrack => 18,
            Self::ElevationTrack => 19,
            Self::KeyLightIntensityTrack => 20,
            Self::KeyLightColorSwatch(idx) if idx < 5 => 21 + idx as u64,
            Self::KeyLightColorSwatch(_) => 21,
        }
    }

    /// 返回指定基节点 `base` 下本子部件的确定性命中节点 ID。
    #[must_use]
    pub const fn hit_node(self, base: u64) -> u64 {
        base.wrapping_add(self.sub_id_offset())
    }

    /// 将命中节点 ID 反向解析为 [`LightDirectionPadPart`]。
    #[must_use]
    pub const fn from_hit_node(base: u64, hit: u64) -> Option<Self> {
        match hit.wrapping_sub(base) {
            1 => Some(Self::HemispherePad),
            2 => Some(Self::ExposureTrack),
            3 => Some(Self::EnvRotationTrack),
            4 => Some(Self::EnvIntensityTrack),
            5 => Some(Self::RoughnessTrack),
            6 => Some(Self::MetallicTrack),
            7 => Some(Self::WireframeOpacityTrack),
            8 => Some(Self::WireframeSwatch(0)),
            9 => Some(Self::WireframeSwatch(1)),
            10 => Some(Self::WireframeSwatch(2)),
            11 => Some(Self::WireframeSwatch(3)),
            12 => Some(Self::WireframeSwatch(4)),
            13 => Some(Self::WireframeSwatch(5)),
            14 => Some(Self::ClearRoughness),
            15 => Some(Self::ClearMetallic),
            16 => Some(Self::ResetLighting),
            17 => Some(Self::ResetMaterial),
            18 => Some(Self::AzimuthTrack),
            19 => Some(Self::ElevationTrack),
            20 => Some(Self::KeyLightIntensityTrack),
            21 => Some(Self::KeyLightColorSwatch(0)),
            22 => Some(Self::KeyLightColorSwatch(1)),
            23 => Some(Self::KeyLightColorSwatch(2)),
            24 => Some(Self::KeyLightColorSwatch(3)),
            25 => Some(Self::KeyLightColorSwatch(4)),
            _ => None,
        }
    }

    /// 返回该子部件是否支持连续指针拖拽调节。
    #[must_use]
    pub const fn is_draggable(self) -> bool {
        matches!(
            self,
            Self::HemispherePad
                | Self::ExposureTrack
                | Self::EnvRotationTrack
                | Self::EnvIntensityTrack
                | Self::RoughnessTrack
                | Self::MetallicTrack
                | Self::WireframeOpacityTrack
                | Self::AzimuthTrack
                | Self::ElevationTrack
                | Self::KeyLightIntensityTrack
        )
    }
}

/// [`LightDirectionPad3DDesc`] 的子部件布局矩形集合。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightDirectionPadLayout {
    /// 面板外框矩形。
    pub panel_rect: Rect,
    /// 标题行矩形。
    pub header_rect: Rect,
    /// 圆形虚拟半球板外接正方形矩形。
    pub pad_rect: Rect,
    /// 曝光滑条轨道矩形。
    pub exposure_track: Rect,
    /// IBL 旋转滑条轨道矩形。
    pub env_rotation_track: Rect,
    /// IBL 强度滑条轨道矩形。
    pub env_intensity_track: Rect,
    /// 粗糙度滑条轨道矩形。
    pub roughness_track: Rect,
    /// 金属度滑条轨道矩形。
    pub metallic_track: Rect,
    /// 线框透明度滑条轨道矩形。
    pub wireframe_opacity_track: Rect,
    /// 6 套预设线框配色色板矩形。
    pub wireframe_swatches: [Rect; 6],
    /// 主方向光强度滑条轨道矩形。
    pub key_light_intensity_track: Rect,
    /// 5 套预设主方向光颜色色板矩形。
    pub key_light_color_swatches: [Rect; 5],
    /// Azimuth 方位角降级滑条轨道矩形。
    pub azimuth_track: Rect,
    /// Elevation 仰角降级滑条轨道矩形。
    pub elevation_track: Rect,
    /// 清除粗糙度覆盖按钮矩形。
    pub clear_roughness_rect: Rect,
    /// 清除金属度覆盖按钮矩形。
    pub clear_metallic_rect: Rect,
    /// 重置光照参数按钮矩形。
    pub reset_lighting_rect: Rect,
    /// 清除全部材质覆盖按钮矩形。
    pub reset_material_rect: Rect,
}

impl LightDirectionPadLayout {
    /// 返回指定子部件对应的命中/绘制矩形。
    #[must_use]
    pub const fn rect_for_part(&self, part: LightDirectionPadPart) -> Rect {
        match part {
            LightDirectionPadPart::HemispherePad => self.pad_rect,
            LightDirectionPadPart::ExposureTrack => self.exposure_track,
            LightDirectionPadPart::EnvRotationTrack => self.env_rotation_track,
            LightDirectionPadPart::EnvIntensityTrack => self.env_intensity_track,
            LightDirectionPadPart::RoughnessTrack => self.roughness_track,
            LightDirectionPadPart::MetallicTrack => self.metallic_track,
            LightDirectionPadPart::WireframeOpacityTrack => self.wireframe_opacity_track,
            LightDirectionPadPart::WireframeSwatch(idx) if idx < 6 => {
                self.wireframe_swatches[idx as usize]
            }
            LightDirectionPadPart::WireframeSwatch(_) => self.wireframe_swatches[0],
            LightDirectionPadPart::ClearRoughness => self.clear_roughness_rect,
            LightDirectionPadPart::ClearMetallic => self.clear_metallic_rect,
            LightDirectionPadPart::ResetLighting => self.reset_lighting_rect,
            LightDirectionPadPart::ResetMaterial => self.reset_material_rect,
            LightDirectionPadPart::AzimuthTrack => self.azimuth_track,
            LightDirectionPadPart::ElevationTrack => self.elevation_track,
            LightDirectionPadPart::KeyLightIntensityTrack => self.key_light_intensity_track,
            LightDirectionPadPart::KeyLightColorSwatch(idx) if idx < 5 => {
                self.key_light_color_swatches[idx as usize]
            }
            LightDirectionPadPart::KeyLightColorSwatch(_) => self.key_light_color_swatches[0],
        }
    }
}

/// 独立 [`LightDirectionPad3D`] 光照与环境参数面板描述符。
#[derive(Debug, Clone, PartialEq)]
pub struct LightDirectionPad3DDesc<'a> {
    /// 世界空间主方向光方向向量（指向光源）。
    pub key_light_dir: [f32; 3],
    /// 主方向光强度（`0.0..=10.0`）。
    pub key_light_intensity: f32,
    /// 主方向光颜色（线性 RGB）。
    pub key_light_color: [f32; 3],
    /// HDR 色调映射前曝光系数（`0.1..=4.0`）。
    pub exposure: f32,
    /// IBL 环境光绕世界上轴旋转角度（弧度，`0..=2π`）。
    pub env_rotation_rad: f32,
    /// IBL 环境光整体亮度倍率（`0.0..=3.0`）。
    pub env_intensity: f32,
    /// 可选材质调试覆盖粗糙度（`0.04..=1.0`）。
    pub roughness: f32,
    /// 当前是否处于粗糙度显式覆盖态（`false` 表示遵循原生材质）。
    pub roughness_overridden: bool,
    /// 可选材质调试覆盖金属度（`0.0..=1.0`）。
    pub metallic: f32,
    /// 当前是否处于金属度显式覆盖态（`false` 表示遵循原生材质）。
    pub metallic_overridden: bool,
    /// 线框高亮 RGBA 颜色。
    pub wireframe_color: [f32; 4],
    /// 线框透明度倍率（`0.0..=1.0`）。
    pub wireframe_opacity: f32,
    /// 是否显示半球板下方的曝光/IBL 与可选材质控件（默认 `true`）。
    pub show_material_controls: bool,
    /// 是否显式显示 Azimuth/Elevation 双滑块降级路径（默认 `true`）。
    pub show_azimuth_elevation_fallback: bool,
    /// 可自定义展示文案。
    pub labels: LightDirectionPad3DLabels<'a>,
    /// 当前悬停子部件。
    pub hovered_part: Option<LightDirectionPadPart>,
    /// 当前按下/拖拽中的子部件。
    pub active_part: Option<LightDirectionPadPart>,
    /// 是否发射交互命中区域。
    pub interactive: bool,
    /// 虚拟半球板直径（逻辑像素，默认 `136.0`）。
    pub pad_size: f32,
    /// 面板无障碍替代描述文本。
    pub alt: &'a str,
    /// 基准绘制顺序键。
    pub z: u16,
    /// 整体不透明度（`0.0..=1.0`）。
    pub opacity: f32,
}

impl Default for LightDirectionPad3DDesc<'static> {
    fn default() -> Self {
        Self::from_lighting(
            &LightingConfig::default(),
            &Viewport3DDisplaySettings::default(),
        )
    }
}

impl<'a> LightDirectionPad3DDesc<'a> {
    /// 使用指定主光方向创建光照面板描述符。
    #[must_use]
    pub fn new(key_light_dir: [f32; 3]) -> Self {
        let mut desc = Self::from_lighting(
            &LightingConfig::default(),
            &Viewport3DDisplaySettings::default(),
        );
        desc.key_light_dir = key_light_dir;
        desc
    }

    /// 直接从 [`LightingConfig`] 与 [`Viewport3DDisplaySettings`] 构造光照与环境面板描述符。
    #[must_use]
    pub fn from_lighting(lighting: &LightingConfig, display: &Viewport3DDisplaySettings) -> Self {
        let (env_intensity, env_rotation_rad) = match lighting.environment {
            EnvironmentSource::ProceduralStudio {
                intensity,
                rotation_rad,
            }
            | EnvironmentSource::ExternalCubemap {
                intensity,
                rotation_rad,
                ..
            } => (intensity, rotation_rad),
        };
        Self {
            key_light_dir: lighting.key_light_direction,
            key_light_intensity: lighting.key_light_intensity.clamp(
                LIGHT_PAD_MIN_KEY_LIGHT_INTENSITY,
                LIGHT_PAD_MAX_KEY_LIGHT_INTENSITY,
            ),
            key_light_color: lighting.key_light_color,
            exposure: lighting
                .exposure
                .clamp(LIGHT_PAD_MIN_EXPOSURE, LIGHT_PAD_MAX_EXPOSURE),
            env_rotation_rad: env_rotation_rad.rem_euclid(core::f32::consts::TAU),
            env_intensity: env_intensity.clamp(0.0, LIGHT_PAD_MAX_ENV_INTENSITY),
            roughness: display
                .roughness_override
                .unwrap_or(0.45)
                .clamp(LIGHT_PAD_MIN_ROUGHNESS, LIGHT_PAD_MAX_ROUGHNESS),
            roughness_overridden: display.roughness_override.is_some(),
            metallic: display.metallic_override.unwrap_or(0.0).clamp(0.0, 1.0),
            metallic_overridden: display.metallic_override.is_some(),
            wireframe_color: display.wireframe_color,
            wireframe_opacity: display.wireframe_opacity.clamp(0.0, 1.0),
            show_material_controls: true,
            show_azimuth_elevation_fallback: true,
            labels: LightDirectionPad3DLabels::default(),
            hovered_part: None,
            active_part: None,
            interactive: true,
            pad_size: LIGHT_PAD_3D_DEFAULT_PAD_SIZE,
            alt: "3D Light and Environment",
            z: LIGHT_PAD_3D_DEFAULT_Z,
            opacity: 1.0,
        }
    }

    /// 设置主方向光强度。
    #[must_use]
    pub fn with_key_light_intensity(mut self, intensity: f32) -> Self {
        if intensity.is_finite() {
            self.key_light_intensity = intensity.clamp(
                LIGHT_PAD_MIN_KEY_LIGHT_INTENSITY,
                LIGHT_PAD_MAX_KEY_LIGHT_INTENSITY,
            );
        }
        self
    }

    /// 设置主方向光颜色（线性 RGB）。
    #[must_use]
    pub fn with_key_light_color(mut self, color: [f32; 3]) -> Self {
        if color.iter().all(|c| c.is_finite()) {
            self.key_light_color = [
                color[0].clamp(0.0, 1.0),
                color[1].clamp(0.0, 1.0),
                color[2].clamp(0.0, 1.0),
            ];
        }
        self
    }

    /// 设置曝光系数。
    #[must_use]
    pub fn with_exposure(mut self, exposure: f32) -> Self {
        if exposure.is_finite() {
            self.exposure = exposure.clamp(LIGHT_PAD_MIN_EXPOSURE, LIGHT_PAD_MAX_EXPOSURE);
        }
        self
    }

    /// 设置 IBL 环境光旋转角度（弧度）。
    #[must_use]
    pub fn with_env_rotation_rad(mut self, rotation_rad: f32) -> Self {
        if rotation_rad.is_finite() {
            self.env_rotation_rad = rotation_rad.rem_euclid(core::f32::consts::TAU);
        }
        self
    }

    /// 设置 IBL 环境光强度倍率。
    #[must_use]
    pub fn with_env_intensity(mut self, intensity: f32) -> Self {
        if intensity.is_finite() {
            self.env_intensity = intensity.clamp(0.0, LIGHT_PAD_MAX_ENV_INTENSITY);
        }
        self
    }

    /// 设置粗糙度覆盖值。
    #[must_use]
    pub fn with_roughness(mut self, roughness: f32) -> Self {
        if roughness.is_finite() {
            self.roughness = roughness.clamp(LIGHT_PAD_MIN_ROUGHNESS, LIGHT_PAD_MAX_ROUGHNESS);
        }
        self
    }

    /// 标记粗糙度是否处于显式覆盖态。
    #[must_use]
    pub const fn with_roughness_overridden(mut self, overridden: bool) -> Self {
        self.roughness_overridden = overridden;
        self
    }

    /// 设置金属度覆盖值。
    #[must_use]
    pub fn with_metallic(mut self, metallic: f32) -> Self {
        if metallic.is_finite() {
            self.metallic = metallic.clamp(0.0, 1.0);
        }
        self
    }

    /// 标记金属度是否处于显式覆盖态。
    #[must_use]
    pub const fn with_metallic_overridden(mut self, overridden: bool) -> Self {
        self.metallic_overridden = overridden;
        self
    }

    /// 设置是否显示伴生参数控件。
    #[must_use]
    pub const fn with_show_material_controls(mut self, show: bool) -> Self {
        self.show_material_controls = show;
        self
    }

    /// 设置是否显示 Azimuth/Elevation 双滑块降级路径。
    #[must_use]
    pub const fn with_show_azimuth_elevation_fallback(mut self, show: bool) -> Self {
        self.show_azimuth_elevation_fallback = show;
        self
    }

    /// 设置自定义展示文案。
    #[must_use]
    pub const fn with_labels(mut self, labels: LightDirectionPad3DLabels<'a>) -> Self {
        self.labels = labels;
        self
    }

    /// 设置当前悬停子部件。
    #[must_use]
    pub const fn with_hovered_part(mut self, part: Option<LightDirectionPadPart>) -> Self {
        self.hovered_part = part;
        self
    }

    /// 设置当前按下/拖拽子部件。
    #[must_use]
    pub const fn with_active_part(mut self, part: Option<LightDirectionPadPart>) -> Self {
        self.active_part = part;
        self
    }

    /// 设置是否可交互。
    #[must_use]
    pub const fn with_interactive(mut self, interactive: bool) -> Self {
        self.interactive = interactive;
        self
    }

    /// 设置虚拟半球板直径（逻辑像素）。
    #[must_use]
    pub fn with_pad_size(mut self, size: f32) -> Self {
        if size.is_finite() && size >= 48.0 {
            self.pad_size = size;
        }
        self
    }

    /// 设置基准绘制顺序键。
    #[must_use]
    pub const fn with_z(mut self, z: u16) -> Self {
        self.z = z;
        self
    }

    /// 返回当前配置下建议的面板高度（逻辑像素）。
    #[must_use]
    pub fn preferred_height(&self) -> f32 {
        let mut h = PANEL_PADDING * 2.0 + HEADER_HEIGHT + SECTION_GAP + self.pad_size;
        if self.show_azimuth_elevation_fallback {
            h += SECTION_GAP + SLIDER_ROW_HEIGHT * 2.0 + ITEM_GAP;
        }
        if self.show_material_controls {
            // 主光强度 + 5 色板 + 曝光 + IBL 旋转/强度 + 粗糙度/金属度 + 线框透明度 + 线框色板 + 底部重置按钮行。
            h += SECTION_GAP
                + SLIDER_ROW_HEIGHT * 7.0
                + ITEM_GAP * 6.0
                + SECTION_GAP
                + HEADER_HEIGHT
                + ITEM_GAP
                + SWATCH_ROW_HEIGHT
                + SECTION_GAP
                + HEADER_HEIGHT
                + ITEM_GAP
                + SWATCH_ROW_HEIGHT
                + SECTION_GAP
                + ACTION_ROW_HEIGHT;
        }
        h
    }

    /// 返回指定滑条子部件对应的标准 `unbound_widgets::SliderDesc`（供上层按标准控件体系装配/降级）。
    #[must_use]
    pub fn slider_desc_for_part(
        &self,
        part: LightDirectionPadPart,
        rect: Rect,
    ) -> Option<SliderDesc> {
        let (az_deg, el_deg) = light_dir_to_azimuth_elevation_deg(self.key_light_dir);
        match part {
            LightDirectionPadPart::AzimuthTrack => Some(
                SliderDesc::new(rect, self.labels.azimuth, az_deg, -180.0, 180.0)
                    .with_accessible_name(self.labels.azimuth)
                    .with_step(1.0),
            ),
            LightDirectionPadPart::ElevationTrack => Some(
                SliderDesc::new(rect, self.labels.elevation, el_deg, 5.0, 90.0)
                    .with_accessible_name(self.labels.elevation)
                    .with_step(1.0),
            ),
            LightDirectionPadPart::KeyLightIntensityTrack => Some(
                SliderDesc::new(
                    rect,
                    self.labels.key_light_intensity,
                    self.key_light_intensity,
                    LIGHT_PAD_MIN_KEY_LIGHT_INTENSITY,
                    LIGHT_PAD_MAX_KEY_LIGHT_INTENSITY,
                )
                .with_accessible_name(self.labels.key_light_intensity)
                .with_step(0.1),
            ),
            LightDirectionPadPart::ExposureTrack => Some(
                SliderDesc::new(
                    rect,
                    self.labels.exposure,
                    self.exposure,
                    LIGHT_PAD_MIN_EXPOSURE,
                    LIGHT_PAD_MAX_EXPOSURE,
                )
                .with_accessible_name(self.labels.exposure)
                .with_step(0.05),
            ),
            LightDirectionPadPart::EnvRotationTrack => Some(
                SliderDesc::new(
                    rect,
                    self.labels.env_rotation,
                    self.env_rotation_rad.to_degrees().rem_euclid(360.0),
                    0.0,
                    360.0,
                )
                .with_accessible_name(self.labels.env_rotation)
                .with_step(1.0),
            ),
            LightDirectionPadPart::EnvIntensityTrack => Some(
                SliderDesc::new(
                    rect,
                    self.labels.env_intensity,
                    self.env_intensity,
                    0.0,
                    LIGHT_PAD_MAX_ENV_INTENSITY,
                )
                .with_accessible_name(self.labels.env_intensity)
                .with_step(0.05),
            ),
            LightDirectionPadPart::RoughnessTrack => Some(
                SliderDesc::new(
                    rect,
                    self.labels.roughness,
                    self.roughness,
                    LIGHT_PAD_MIN_ROUGHNESS,
                    LIGHT_PAD_MAX_ROUGHNESS,
                )
                .with_accessible_name(self.labels.roughness)
                .with_step(0.01),
            ),
            LightDirectionPadPart::MetallicTrack => Some(
                SliderDesc::new(rect, self.labels.metallic, self.metallic, 0.0, 1.0)
                    .with_accessible_name(self.labels.metallic)
                    .with_step(0.01),
            ),
            LightDirectionPadPart::WireframeOpacityTrack => Some(
                SliderDesc::new(
                    rect,
                    self.labels.wireframe_opacity,
                    self.wireframe_opacity,
                    0.0,
                    1.0,
                )
                .with_accessible_name(self.labels.wireframe_opacity)
                .with_step(0.01),
            ),
            _ => None,
        }
    }

    /// 返回指定色板子部件对应的标准 `unbound_widgets::ColorSwatchDesc`（供上层按标准控件体系装配/降级）。
    #[must_use]
    pub fn color_swatch_desc_for_part(
        &self,
        part: LightDirectionPadPart,
        rect: Rect,
    ) -> Option<ColorSwatchDesc> {
        match part {
            LightDirectionPadPart::WireframeSwatch(idx) => {
                let rgba = WIREFRAME_COLOR_SWATCHES.get(idx as usize)?;
                let selected = color_matches(self.wireframe_color, *rgba);
                let label = format!("{} {}", self.labels.wireframe_color, idx + 1);
                Some(ColorSwatchDesc::new(rect, Token::ACCENT, label).selected(selected))
            }
            LightDirectionPadPart::KeyLightColorSwatch(idx) => {
                let rgb = KEY_LIGHT_COLOR_SWATCHES.get(idx as usize)?;
                let selected = color_matches_rgb(self.key_light_color, *rgb);
                let label = format!("{} {}", self.labels.key_light_color, idx + 1);
                Some(ColorSwatchDesc::new(rect, Token::WARNING, label).selected(selected))
            }
            _ => None,
        }
    }
}

/// 将 3D 光方向向量转换为 `(azimuth_deg, elevation_deg)`（方位角 `-180..=180`，仰角 `5..=90`）。
#[must_use]
pub fn light_dir_to_azimuth_elevation_deg(dir: [f32; 3]) -> (f32, f32) {
    if !dir.iter().all(|v| v.is_finite()) {
        return (0.0, 90.0);
    }
    let len_sq = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
    if !len_sq.is_finite() || len_sq <= 1e-12 {
        return (0.0, 90.0);
    }
    let inv_len = len_sq.sqrt().recip();
    let x = dir[0] * inv_len;
    let y = dir[1] * inv_len;
    let z = (dir[2] * inv_len).clamp(LIGHT_PAD_MIN_Z_COMPONENT, 1.0);
    let az_deg = y.atan2(x).to_degrees();
    let el_deg = z.asin().to_degrees().clamp(5.0, 90.0);
    (az_deg, el_deg)
}

/// 将 `(azimuth_deg, elevation_deg)` 转换回归一化 3D 光方向向量。
#[must_use]
pub fn azimuth_elevation_deg_to_light_dir(azimuth_deg: f32, elevation_deg: f32) -> [f32; 3] {
    let az = if azimuth_deg.is_finite() {
        azimuth_deg.to_radians()
    } else {
        0.0
    };
    let el = if elevation_deg.is_finite() {
        elevation_deg.clamp(5.0, 90.0).to_radians()
    } else {
        core::f32::consts::FRAC_PI_2
    };
    let cos_el = el.cos();
    let x = cos_el * az.cos();
    let y = cos_el * az.sin();
    let z = el.sin().max(LIGHT_PAD_MIN_Z_COMPONENT);
    let len = (x * x + y * y + z * z).sqrt();
    if !len.is_finite() || len <= 1e-6 {
        return [0.0, 0.0, 1.0];
    }
    [x / len, y / len, z / len]
}

#[must_use]
pub fn hemisphere_point_to_light_dir(local_pos: Vec2, pad_rect: Rect) -> [f32; 3] {
    let valid_rect = pad_rect.origin.x.is_finite()
        && pad_rect.origin.y.is_finite()
        && pad_rect.size.x.is_finite()
        && pad_rect.size.y.is_finite()
        && pad_rect.size.x > 1e-4
        && pad_rect.size.y > 1e-4;
    if !valid_rect || !local_pos.x.is_finite() || !local_pos.y.is_finite() {
        return [0.0, 0.0, 1.0];
    }

    let center = pad_rect.center();
    let radius = pad_rect.size.x.min(pad_rect.size.y) * 0.5;
    if !radius.is_finite() || radius <= 1e-4 {
        return [0.0, 0.0, 1.0];
    }

    let mut nx = (local_pos.x - center.x) / radius;
    let mut ny = (center.y - local_pos.y) / radius;
    if !nx.is_finite() || !ny.is_finite() {
        return [0.0, 0.0, 1.0];
    }

    let max_r_sq = 1.0 - LIGHT_PAD_MIN_Z_COMPONENT * LIGHT_PAD_MIN_Z_COMPONENT;
    let max_r = max_r_sq.sqrt();
    let r_sq = nx * nx + ny * ny;
    if !r_sq.is_finite() {
        return [0.0, 0.0, 1.0];
    }
    if r_sq > max_r_sq {
        let inv_r = r_sq.sqrt().recip();
        nx *= max_r * inv_r;
        ny *= max_r * inv_r;
    }

    let z = (1.0 - (nx * nx + ny * ny))
        .max(0.0)
        .sqrt()
        .max(LIGHT_PAD_MIN_Z_COMPONENT);
    let len = (nx * nx + ny * ny + z * z).sqrt();
    if !len.is_finite() || len <= 1e-6 {
        return [0.0, 0.0, 1.0];
    }
    [nx / len, ny / len, z / len]
}

/// Inverse projection from a 3D light direction vector to its 2D indicator position inside `pad_rect`.
///
/// Non-finite or zero-length direction vectors map safely to `pad_rect.center()`.
#[must_use]
pub fn light_dir_to_hemisphere_point(dir: [f32; 3], pad_rect: Rect) -> Vec2 {
    let center = pad_rect.center();
    let valid_rect = pad_rect.origin.x.is_finite()
        && pad_rect.origin.y.is_finite()
        && pad_rect.size.x.is_finite()
        && pad_rect.size.y.is_finite()
        && pad_rect.size.x > 1e-4
        && pad_rect.size.y > 1e-4;
    if !valid_rect || !dir.iter().all(|v| v.is_finite()) {
        return center;
    }

    let len_sq = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
    if !len_sq.is_finite() || len_sq <= 1e-12 {
        return center;
    }
    let inv_len = len_sq.sqrt().recip();
    let mut ux = dir[0] * inv_len;
    let mut uy = dir[1] * inv_len;

    let max_r = (1.0 - LIGHT_PAD_MIN_Z_COMPONENT * LIGHT_PAD_MIN_Z_COMPONENT).sqrt();
    let r_sq = ux * ux + uy * uy;
    if r_sq > max_r * max_r {
        let scale = max_r / r_sq.sqrt();
        ux *= scale;
        uy *= scale;
    }

    let radius = pad_rect.size.x.min(pad_rect.size.y) * 0.5;
    Vec2::new(center.x + ux * radius, center.y - uy * radius)
}

/// 计算 [`LightDirectionPad3DDesc`] 在给定矩形内的全部确定性子控件布局矩形。
#[must_use]
pub fn compute_light_pad_layout(
    rect: Rect,
    desc: &LightDirectionPad3DDesc<'_>,
) -> LightDirectionPadLayout {
    let inner_x = rect.origin.x + PANEL_PADDING;
    let inner_w = (rect.size.x - PANEL_PADDING * 2.0).max(60.0);
    let mut y = rect.origin.y + PANEL_PADDING;

    let header_rect = Rect::new(inner_x, y, inner_w, HEADER_HEIGHT);
    y += HEADER_HEIGHT + SECTION_GAP;

    let pad_diameter = desc.pad_size.min(inner_w).max(48.0);
    let pad_x = inner_x + (inner_w - pad_diameter) * 0.5;
    let pad_rect = Rect::new(pad_x, y, pad_diameter, pad_diameter);
    y += pad_diameter + SECTION_GAP;

    let slider_track = |row_y: f32| -> Rect {
        Rect::new(inner_x, row_y + (SLIDER_ROW_HEIGHT - 14.0), inner_w, 14.0)
    };

    let azimuth_track = if desc.show_azimuth_elevation_fallback {
        let r = slider_track(y);
        y += SLIDER_ROW_HEIGHT + ITEM_GAP;
        r
    } else {
        Rect::ZERO
    };
    let elevation_track = if desc.show_azimuth_elevation_fallback {
        let r = slider_track(y);
        y += SLIDER_ROW_HEIGHT + SECTION_GAP;
        r
    } else {
        Rect::ZERO
    };

    let key_light_intensity_track = slider_track(y);
    y += SLIDER_ROW_HEIGHT + SECTION_GAP + HEADER_HEIGHT + ITEM_GAP;

    let key_swatch_w = ((inner_w - ITEM_GAP * 4.0) / 5.0).max(12.0);
    let mut key_light_color_swatches = [Rect::ZERO; 5];
    for (idx, slot) in key_light_color_swatches.iter_mut().enumerate() {
        *slot = Rect::new(
            inner_x + idx as f32 * (key_swatch_w + ITEM_GAP),
            y,
            key_swatch_w,
            SWATCH_ROW_HEIGHT,
        );
    }
    y += SWATCH_ROW_HEIGHT + SECTION_GAP;

    let exposure_track = slider_track(y);
    y += SLIDER_ROW_HEIGHT + ITEM_GAP;
    let env_rotation_track = slider_track(y);
    y += SLIDER_ROW_HEIGHT + ITEM_GAP;
    let env_intensity_track = slider_track(y);
    y += SLIDER_ROW_HEIGHT + ITEM_GAP;

    let clear_btn_w = 42.0_f32.min((inner_w * 0.25).max(28.0));
    let clear_roughness_rect = Rect::new(inner_x + inner_w - clear_btn_w, y, clear_btn_w, 14.0);
    let roughness_track = slider_track(y);
    y += SLIDER_ROW_HEIGHT + ITEM_GAP;
    let clear_metallic_rect = Rect::new(inner_x + inner_w - clear_btn_w, y, clear_btn_w, 14.0);
    let metallic_track = slider_track(y);
    y += SLIDER_ROW_HEIGHT + ITEM_GAP;
    let wireframe_opacity_track = slider_track(y);
    y += SLIDER_ROW_HEIGHT + SECTION_GAP + HEADER_HEIGHT + ITEM_GAP;

    let swatch_w = ((inner_w - ITEM_GAP * 5.0) / 6.0).max(12.0);
    let mut wireframe_swatches = [Rect::ZERO; 6];
    for (idx, slot) in wireframe_swatches.iter_mut().enumerate() {
        *slot = Rect::new(
            inner_x + idx as f32 * (swatch_w + ITEM_GAP),
            y,
            swatch_w,
            SWATCH_ROW_HEIGHT,
        );
    }
    y += SWATCH_ROW_HEIGHT + SECTION_GAP;

    let half_w = ((inner_w - ITEM_GAP) * 0.5).max(24.0);
    let reset_lighting_rect = Rect::new(inner_x, y, half_w, ACTION_ROW_HEIGHT);
    let reset_material_rect = Rect::new(inner_x + half_w + ITEM_GAP, y, half_w, ACTION_ROW_HEIGHT);

    LightDirectionPadLayout {
        panel_rect: rect,
        header_rect,
        pad_rect,
        exposure_track,
        env_rotation_track,
        env_intensity_track,
        roughness_track,
        metallic_track,
        wireframe_opacity_track,
        wireframe_swatches,
        key_light_intensity_track,
        key_light_color_swatches,
        azimuth_track,
        elevation_track,
        clear_roughness_rect,
        clear_metallic_rect,
        reset_lighting_rect,
        reset_material_rect,
    }
}

#[inline]
fn slider_fraction(pointer_pos: Vec2, track_rect: Rect) -> Option<f32> {
    if !pointer_pos.x.is_finite()
        || !pointer_pos.y.is_finite()
        || !track_rect.origin.x.is_finite()
        || !track_rect.size.x.is_finite()
        || track_rect.size.x <= 1e-4
    {
        return None;
    }
    Some(((pointer_pos.x - track_rect.origin.x) / track_rect.size.x).clamp(0.0, 1.0))
}

/// 将 [`LightDirectionPadPart`] 上的指针交互映射为 [`Viewport3DEvent`]。
#[must_use]
pub fn light_pad_event_for_part(
    part: LightDirectionPadPart,
    pointer_pos: Vec2,
    rect: Rect,
    desc: &LightDirectionPad3DDesc<'_>,
) -> Option<Viewport3DEvent> {
    let is_dir_part = matches!(
        part,
        LightDirectionPadPart::HemispherePad
            | LightDirectionPadPart::AzimuthTrack
            | LightDirectionPadPart::ElevationTrack
    );
    if !desc.show_material_controls && !is_dir_part {
        return None;
    }
    let layout = compute_light_pad_layout(rect, desc);
    light_pad_event_for_part_with_layout(part, pointer_pos, &layout, desc)
}

/// 复用预计算的 [`LightDirectionPadLayout`] 将指针交互映射为 [`Viewport3DEvent`]，
/// 避免高频 `PointerMove` 拖曳期间重复计算整个光照面板布局。
#[must_use]
pub fn light_pad_event_for_part_with_layout(
    part: LightDirectionPadPart,
    pointer_pos: Vec2,
    layout: &LightDirectionPadLayout,
    desc: &LightDirectionPad3DDesc<'_>,
) -> Option<Viewport3DEvent> {
    let is_dir_part = matches!(
        part,
        LightDirectionPadPart::HemispherePad
            | LightDirectionPadPart::AzimuthTrack
            | LightDirectionPadPart::ElevationTrack
    );
    if !desc.show_material_controls && !is_dir_part {
        return None;
    }
    match part {
        LightDirectionPadPart::HemispherePad => Some(Viewport3DEvent::SetKeyLightDir(
            hemisphere_point_to_light_dir(pointer_pos, layout.pad_rect),
        )),
        LightDirectionPadPart::AzimuthTrack => {
            let t = slider_fraction(pointer_pos, layout.azimuth_track)?;
            let (_, el_deg) = light_dir_to_azimuth_elevation_deg(desc.key_light_dir);
            let az_deg = -180.0 + t * 360.0;
            Some(Viewport3DEvent::SetKeyLightDir(
                azimuth_elevation_deg_to_light_dir(az_deg, el_deg),
            ))
        }
        LightDirectionPadPart::ElevationTrack => {
            let t = slider_fraction(pointer_pos, layout.elevation_track)?;
            let (az_deg, _) = light_dir_to_azimuth_elevation_deg(desc.key_light_dir);
            let el_deg = 5.0 + t * 85.0;
            Some(Viewport3DEvent::SetKeyLightDir(
                azimuth_elevation_deg_to_light_dir(az_deg, el_deg),
            ))
        }
        LightDirectionPadPart::KeyLightIntensityTrack => {
            let t = slider_fraction(pointer_pos, layout.key_light_intensity_track)?;
            let intensity = LIGHT_PAD_MIN_KEY_LIGHT_INTENSITY
                + t * (LIGHT_PAD_MAX_KEY_LIGHT_INTENSITY - LIGHT_PAD_MIN_KEY_LIGHT_INTENSITY);
            Some(Viewport3DEvent::SetKeyLightIntensity(intensity))
        }
        LightDirectionPadPart::KeyLightColorSwatch(idx) => {
            let rgb = KEY_LIGHT_COLOR_SWATCHES.get(idx as usize)?;
            Some(Viewport3DEvent::SetKeyLightColor(*rgb))
        }
        LightDirectionPadPart::ExposureTrack => {
            let t = slider_fraction(pointer_pos, layout.exposure_track)?;
            let exposure =
                LIGHT_PAD_MIN_EXPOSURE + t * (LIGHT_PAD_MAX_EXPOSURE - LIGHT_PAD_MIN_EXPOSURE);
            Some(Viewport3DEvent::SetExposure(exposure))
        }
        LightDirectionPadPart::EnvRotationTrack => {
            let t = slider_fraction(pointer_pos, layout.env_rotation_track)?;
            Some(Viewport3DEvent::SetEnvironmentRotation(
                t * core::f32::consts::TAU,
            ))
        }
        LightDirectionPadPart::EnvIntensityTrack => {
            let t = slider_fraction(pointer_pos, layout.env_intensity_track)?;
            Some(Viewport3DEvent::SetEnvironmentIntensity(
                t * LIGHT_PAD_MAX_ENV_INTENSITY,
            ))
        }
        LightDirectionPadPart::RoughnessTrack => {
            let t = slider_fraction(pointer_pos, layout.roughness_track)?;
            let roughness =
                LIGHT_PAD_MIN_ROUGHNESS + t * (LIGHT_PAD_MAX_ROUGHNESS - LIGHT_PAD_MIN_ROUGHNESS);
            Some(Viewport3DEvent::SetRoughness(roughness))
        }
        LightDirectionPadPart::MetallicTrack => {
            let t = slider_fraction(pointer_pos, layout.metallic_track)?;
            Some(Viewport3DEvent::SetMetallic(t))
        }
        LightDirectionPadPart::WireframeOpacityTrack => {
            let t = slider_fraction(pointer_pos, layout.wireframe_opacity_track)?;
            Some(Viewport3DEvent::SetWireframeOpacity(t))
        }
        LightDirectionPadPart::WireframeSwatch(idx) => {
            let swatch = WIREFRAME_COLOR_SWATCHES.get(idx as usize)?;
            Some(Viewport3DEvent::SetWireframeColor(*swatch))
        }
        LightDirectionPadPart::ClearRoughness => Some(Viewport3DEvent::ClearRoughnessOverride),
        LightDirectionPadPart::ClearMetallic => Some(Viewport3DEvent::ClearMetallicOverride),
        LightDirectionPadPart::ResetLighting => Some(Viewport3DEvent::ResetLighting),
        LightDirectionPadPart::ResetMaterial => Some(Viewport3DEvent::ResetMaterialOverrides),
    }
}

/// 将子命中节点交互直接映射为 [`Viewport3DEvent`]。
#[must_use]
pub fn light_pad_event_for_interaction(
    base: u64,
    hit_node: u64,
    pointer_pos: Vec2,
    rect: Rect,
    desc: &LightDirectionPad3DDesc<'_>,
) -> Option<Viewport3DEvent> {
    let part = LightDirectionPadPart::from_hit_node(base, hit_node)?;
    light_pad_event_for_part(part, pointer_pos, rect, desc)
}

#[inline]
fn rgba_f32_to_u8(rgba: [f32; 4]) -> [u8; 4] {
    [
        (rgba[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgba[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgba[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgba[3].clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

#[inline]
fn color_matches(a: [f32; 4], b: [f32; 4]) -> bool {
    (a[0] - b[0]).abs() < 0.03 && (a[1] - b[1]).abs() < 0.03 && (a[2] - b[2]).abs() < 0.03
}

#[inline]
fn color_matches_rgb(a: [f32; 3], b: [f32; 3]) -> bool {
    (a[0] - b[0]).abs() < 0.03 && (a[1] - b[1]).abs() < 0.03 && (a[2] - b[2]).abs() < 0.03
}

struct PadSliderSpec<'a> {
    part: LightDirectionPadPart,
    track_rect: Rect,
    label: &'a str,
    value_text: &'a str,
    frac: f32,
    val: f32,
    min_val: f32,
    max_val: f32,
    step: f64,
}

/// 灯光方向盘子控件绘制上下文，避免多个闭包同时可变捕获输出容器。
struct PadDrawCtx<'a, 'b, F> {
    node: u64,
    desc: &'a LightDirectionPad3DDesc<'b>,
    opacity: f32,
    ctrl_z: u16,
    reticle_z: u16,
    fg_z: u16,
    active_interactive: bool,
    disabled: bool,
    primitives: &'a mut Vec<GpuPrimitiveInstance>,
    payloads: &'a mut Vec<GpuPayload>,
    sub_hits: &'a mut Vec<HitRegion>,
    sub_a11y: &'a mut Vec<(u64, A11yNode)>,
    shape: &'a mut F,
}

impl<F> PadDrawCtx<'_, '_, F>
where
    F: FnMut(&str, Vec2, f32) -> Vec<GlyphQuad>,
{
    fn emit_slider(&mut self, spec: PadSliderSpec<'_>) {
        let label_origin = Vec2::new(spec.track_rect.origin.x, spec.track_rect.origin.y - 16.0);
        let label_quads = (self.shape)(spec.label, label_origin, 11.0);
        glyphs_with_opacity(
            &label_quads,
            Token::TEXT_SECONDARY,
            self.opacity,
            self.fg_z,
            self.primitives,
            self.payloads,
        );
        let value_origin = Vec2::new(
            spec.track_rect.origin.x + spec.track_rect.size.x - 44.0,
            spec.track_rect.origin.y - 16.0,
        );
        let value_quads = (self.shape)(spec.value_text, value_origin, 11.0);
        glyphs_with_opacity(
            &value_quads,
            Token::TEXT_PRIMARY,
            self.opacity,
            self.fg_z,
            self.primitives,
            self.payloads,
        );

        let clamped = spec.frac.clamp(0.0, 1.0);
        let bar_y = spec.track_rect.origin.y + (spec.track_rect.size.y - TRACK_HEIGHT) * 0.5;
        let bar_rect = Rect::new(
            spec.track_rect.origin.x,
            bar_y,
            spec.track_rect.size.x,
            TRACK_HEIGHT,
        );
        let mut bg = surface(
            bar_rect,
            TRACK_HEIGHT * 0.5,
            Token::CONTROL_TRACK,
            self.ctrl_z,
        );
        bg.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(self.ctrl_z, self.opacity);
        self.primitives.push(bg);

        let fill_w = spec.track_rect.size.x * clamped;
        if fill_w > 0.5 {
            let fill_rect = Rect::new(spec.track_rect.origin.x, bar_y, fill_w, TRACK_HEIGHT);
            let mut fill = surface(fill_rect, TRACK_HEIGHT * 0.5, Token::ACCENT, self.reticle_z);
            fill.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(self.reticle_z, self.opacity);
            self.primitives.push(fill);
        }

        let hot =
            self.desc.hovered_part == Some(spec.part) || self.desc.active_part == Some(spec.part);
        let thumb_r = if hot {
            THUMB_DIAMETER * 0.5 + 1.0
        } else {
            THUMB_DIAMETER * 0.5
        };
        let thumb_cx = spec.track_rect.origin.x + spec.track_rect.size.x * clamped;
        let thumb_cy = spec.track_rect.origin.y + spec.track_rect.size.y * 0.5;
        let thumb_rect = Rect::new(
            thumb_cx - thumb_r,
            thumb_cy - thumb_r,
            thumb_r * 2.0,
            thumb_r * 2.0,
        );
        let mut thumb = instance(
            thumb_rect,
            [thumb_r; 4],
            Token::CONTROL_THUMB,
            Token::ACCENT,
            1.5,
            0.0,
            PrimType::RoundedRect,
            SubElement::Content,
            self.fg_z,
        );
        thumb.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(self.fg_z, self.opacity);
        self.primitives.push(thumb);

        let part_node = spec.part.hit_node(self.node);
        self.sub_a11y.push((
            part_node,
            A11yNode::new(Role::Slider, spec.label.to_owned(), spec.track_rect)
                .with_value(spec.value_text.to_owned())
                .with_numeric_value(f64::from(spec.val))
                .with_numeric_range(
                    f64::from(spec.min_val),
                    f64::from(spec.max_val),
                    Some(spec.step),
                )
                .with_focusable(self.active_interactive)
                .disabled(self.disabled),
        ));
        if self.active_interactive {
            self.sub_hits.push(
                HitRegion::new(
                    part_node,
                    CONTROL_LAYER,
                    u32::from(self.fg_z),
                    spec.track_rect,
                )
                .with_shape(Shape::Rect)
                .with_cursor(CursorKind::Pointer),
            );
        }
    }

    fn emit_action_button(
        &mut self,
        part: LightDirectionPadPart,
        btn_rect: Rect,
        label: &str,
        enabled: bool,
    ) {
        let btn_enabled = self.active_interactive && enabled;
        let btn_opacity = if enabled {
            self.opacity
        } else {
            self.opacity * 0.45
        };
        let hot = self.desc.hovered_part == Some(part);
        let active = self.desc.active_part == Some(part);
        let (fill, border) = if active && btn_enabled {
            (Token::PRESSED, Token::OUTLINE_STRONG)
        } else if hot && btn_enabled {
            (Token::HOVER, Token::OUTLINE_STRONG)
        } else {
            (Token::SURFACE_SUNKEN, Token::OUTLINE)
        };
        let mut bg = outlined(
            btn_rect,
            CONTROL_RADIUS,
            fill,
            border,
            1.0,
            0.0,
            self.ctrl_z,
        );
        bg.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(self.ctrl_z, btn_opacity);
        self.primitives.push(bg);
        let text_origin = Vec2::new(
            btn_rect.origin.x + 6.0,
            btn_rect.origin.y + (btn_rect.size.y - 10.5) * 0.5,
        );
        let quads = (self.shape)(label, text_origin, 10.5);
        glyphs_with_opacity(
            &quads,
            Token::TEXT_PRIMARY,
            btn_opacity,
            self.fg_z,
            self.primitives,
            self.payloads,
        );
        let part_node = part.hit_node(self.node);
        let mut btn_a11y = A11yNode::new(Role::Button, label.to_owned(), btn_rect)
            .with_focusable(btn_enabled)
            .disabled(!btn_enabled);
        if btn_enabled {
            btn_a11y = btn_a11y.clickable();
        }
        self.sub_a11y.push((part_node, btn_a11y));
        if btn_enabled {
            self.sub_hits.push(
                HitRegion::new(part_node, CONTROL_LAYER, u32::from(self.fg_z), btn_rect)
                    .with_shape(Shape::Rounded {
                        radii: [CONTROL_RADIUS; 4],
                        corner_n: 2.0,
                    })
                    .with_cursor(CursorKind::Pointer),
            );
        }
    }
}

/// 不带字形整形器发射独立 [`LightDirectionPad3D`] 控件。
#[must_use]
pub fn emit_light_direction_pad_3d(
    node: u64,
    rect: Rect,
    desc: &LightDirectionPad3DDesc<'_>,
    state: ControlState,
) -> WidgetOutput {
    emit_light_direction_pad_3d_with_shaper(node, rect, desc, state, |_, _, _| Vec::new())
}

#[must_use]
pub fn emit_light_direction_pad_3d_with_shaper<F>(
    node: u64,
    rect: Rect,
    desc: &LightDirectionPad3DDesc<'_>,
    state: ControlState,
    mut shape: F,
) -> WidgetOutput
where
    F: FnMut(&str, Vec2, f32) -> Vec<GlyphQuad>,
{
    let valid_rect = rect.origin.x.is_finite()
        && rect.origin.y.is_finite()
        && rect.size.x.is_finite()
        && rect.size.y.is_finite()
        && rect.size.x > 4.0
        && rect.size.y > 4.0;
    if !valid_rect {
        return WidgetOutput::default();
    }

    let opacity = if state.disabled { 0.45 } else { 1.0 };
    let layout = compute_light_pad_layout(rect, desc);
    let base_z = desc.z;
    let ctrl_z = base_z.saturating_add(1);
    let reticle_z = base_z.saturating_add(2);
    let fg_z = base_z.saturating_add(3);

    let mut primitives = Vec::with_capacity(64);
    let mut payloads: Vec<GpuPayload> = Vec::new();
    let mut sub_hits = Vec::with_capacity(25);
    let mut sub_a11y: Vec<(u64, A11yNode)> = Vec::with_capacity(25);

    // 灯光方向盘外框容器统一经 `SurfaceChrome::card` 解析，响应全局 `SurfaceStyle` 与高对比度降级。
    let chrome = SurfaceChrome::card(rect, base_z)
        .with_node(node)
        .with_radius(PANEL_RADIUS)
        .with_border_width(1.0)
        .with_opacity(opacity);

    let title_quads = shape(desc.labels.title, layout.header_rect.origin, 12.0);
    glyphs_with_opacity(
        &title_quads,
        Token::TEXT_PRIMARY,
        opacity,
        fg_z,
        &mut primitives,
        &mut payloads,
    );

    // 1. Virtual hemisphere pad (analytic disc + elevation rings + crosshairs + light dot).
    let pad_rect = layout.pad_rect;
    let center = pad_rect.center();
    let radius = pad_rect.size.x.min(pad_rect.size.y) * 0.5;
    let pad_hot = desc.hovered_part == Some(LightDirectionPadPart::HemispherePad)
        || desc.active_part == Some(LightDirectionPadPart::HemispherePad);
    let pad_border = if pad_hot {
        Token::OUTLINE_STRONG
    } else {
        Token::OUTLINE
    };
    let mut disc = outlined(
        pad_rect,
        radius,
        Token::SURFACE_SUNKEN,
        pad_border,
        1.25,
        0.0,
        ctrl_z,
    );
    disc.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(ctrl_z, opacity);
    primitives.push(disc);

    // Analytic concentric elevation rings at 30 deg (r = 0.866) and 60 deg (r = 0.5).
    for ring_scale in [0.5_f32, 0.866_025_4_f32] {
        arc_stroke(
            [center.x, center.y],
            (radius * ring_scale).max(2.0),
            0.0,
            core::f32::consts::TAU,
            1.0,
            Token::DIVIDER,
            0.55 * opacity,
            reticle_z,
            &mut primitives,
            &mut payloads,
        );
    }

    // Azimuth crosshair lines.
    polyline_stroke(
        &[
            [center.x - radius + 4.0, center.y],
            [center.x + radius - 4.0, center.y],
        ],
        1.0,
        Token::DIVIDER,
        0.5 * opacity,
        reticle_z,
        &mut primitives,
        &mut payloads,
    );
    polyline_stroke(
        &[
            [center.x, center.y - radius + 4.0],
            [center.x, center.y + radius - 4.0],
        ],
        1.0,
        Token::DIVIDER,
        0.5 * opacity,
        reticle_z,
        &mut primitives,
        &mut payloads,
    );

    // Light direction ray and handle dot.
    let light_pt = light_dir_to_hemisphere_point(desc.key_light_dir, pad_rect);
    polyline_stroke(
        &[[center.x, center.y], [light_pt.x, light_pt.y]],
        1.75,
        Token::ACCENT,
        0.85 * opacity,
        reticle_z,
        &mut primitives,
        &mut payloads,
    );
    let handle_r = if pad_hot {
        LIGHT_HANDLE_RADIUS + 1.5
    } else {
        LIGHT_HANDLE_RADIUS
    };
    let handle_rect = Rect::new(
        light_pt.x - handle_r,
        light_pt.y - handle_r,
        handle_r * 2.0,
        handle_r * 2.0,
    );
    let mut handle = instance(
        handle_rect,
        [handle_r; 4],
        Token::WARNING,
        if pad_hot {
            Token::TEXT_PRIMARY
        } else {
            Token::ON_ACCENT
        },
        1.5,
        0.0,
        PrimType::RoundedRect,
        SubElement::Content,
        fg_z,
    );
    handle.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(fg_z, opacity);
    primitives.push(handle);

    let active_interactive = desc.interactive && !state.disabled;
    let (az_deg, el_deg) = light_dir_to_azimuth_elevation_deg(desc.key_light_dir);
    let pad_node = LightDirectionPadPart::HemispherePad.hit_node(node);
    sub_a11y.push((
        pad_node,
        A11yNode::new(Role::Slider, desc.alt.to_owned(), pad_rect)
            .with_value(format!(
                "{} {az_deg:.0} {}, {} {el_deg:.0} {}",
                desc.labels.azimuth,
                desc.labels.unit_deg,
                desc.labels.elevation,
                desc.labels.unit_deg
            ))
            .with_numeric_value(f64::from(el_deg))
            .with_numeric_range(5.0, 90.0, Some(1.0))
            .with_focusable(active_interactive)
            .disabled(state.disabled),
    ));
    if active_interactive {
        sub_hits.push(
            HitRegion::new(pad_node, CONTROL_LAYER, u32::from(fg_z), pad_rect)
                .with_shape(Shape::Rounded {
                    radii: [radius; 4],
                    corner_n: 2.0,
                })
                .with_cursor(CursorKind::Grab),
        );
    }

    // 2. 经由绘制上下文统一发射伴生滑条、按钮与色板，避免闭包间多重可变借用冲突。
    let mut ctx = PadDrawCtx {
        node,
        desc,
        opacity,
        ctrl_z,
        reticle_z,
        fg_z,
        active_interactive,
        disabled: state.disabled,
        primitives: &mut primitives,
        payloads: &mut payloads,
        sub_hits: &mut sub_hits,
        sub_a11y: &mut sub_a11y,
        shape: &mut shape,
    };

    // 4. Azimuth / Elevation 双滑块降级路径（供纯键盘/屏幕阅读器/标准 SliderDesc 路径使用）。
    if desc.show_azimuth_elevation_fallback {
        let az_frac = (az_deg + 180.0) / 360.0;
        let el_frac = (el_deg - 5.0) / 85.0;
        let az_text = format!("{az_deg:.0} {}", desc.labels.unit_deg);
        ctx.emit_slider(PadSliderSpec {
            part: LightDirectionPadPart::AzimuthTrack,
            track_rect: layout.azimuth_track,
            label: desc.labels.azimuth,
            value_text: &az_text,
            frac: az_frac,
            val: az_deg,
            min_val: -180.0,
            max_val: 180.0,
            step: 1.0,
        });
        let el_text = format!("{el_deg:.0} {}", desc.labels.unit_deg);
        ctx.emit_slider(PadSliderSpec {
            part: LightDirectionPadPart::ElevationTrack,
            track_rect: layout.elevation_track,
            label: desc.labels.elevation,
            value_text: &el_text,
            frac: el_frac,
            val: el_deg,
            min_val: 5.0,
            max_val: 90.0,
            step: 1.0,
        });
    }

    // 5. 伴生表面材质与主方向光参数控件。
    if desc.show_material_controls {
        let key_int_frac = (desc.key_light_intensity - LIGHT_PAD_MIN_KEY_LIGHT_INTENSITY)
            / (LIGHT_PAD_MAX_KEY_LIGHT_INTENSITY - LIGHT_PAD_MIN_KEY_LIGHT_INTENSITY);
        let key_int_text = format!("{:.2}", desc.key_light_intensity);
        ctx.emit_slider(PadSliderSpec {
            part: LightDirectionPadPart::KeyLightIntensityTrack,
            track_rect: layout.key_light_intensity_track,
            label: desc.labels.key_light_intensity,
            value_text: &key_int_text,
            frac: key_int_frac,
            val: desc.key_light_intensity,
            min_val: LIGHT_PAD_MIN_KEY_LIGHT_INTENSITY,
            max_val: LIGHT_PAD_MAX_KEY_LIGHT_INTENSITY,
            step: 0.1,
        });

        // 主方向光颜色色板标题与 5 枚预设色块。
        let key_swatch_label_origin = Vec2::new(
            layout.key_light_color_swatches[0].origin.x,
            layout.key_light_color_swatches[0].origin.y - HEADER_HEIGHT - ITEM_GAP,
        );
        let key_swatch_quads =
            (ctx.shape)(desc.labels.key_light_color, key_swatch_label_origin, 11.0);
        glyphs_with_opacity(
            &key_swatch_quads,
            Token::TEXT_SECONDARY,
            opacity,
            fg_z,
            ctx.primitives,
            ctx.payloads,
        );

        for (idx, rgb) in KEY_LIGHT_COLOR_SWATCHES.iter().enumerate() {
            let sw_rect = layout.key_light_color_swatches[idx];
            let part = LightDirectionPadPart::KeyLightColorSwatch(idx as u8);
            let selected = color_matches_rgb(desc.key_light_color, *rgb);
            let hot = desc.hovered_part == Some(part) || desc.active_part == Some(part);

            let mut swatch_fill = surface_colored(
                sw_rect,
                CONTROL_RADIUS,
                SpanColor::Rgba(rgba_f32_to_u8([rgb[0], rgb[1], rgb[2], 1.0])),
                ctrl_z,
            );
            swatch_fill.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(ctrl_z, opacity);
            ctx.primitives.push(swatch_fill);

            let border_tok = if selected {
                Token::TEXT_PRIMARY
            } else if hot {
                Token::OUTLINE_STRONG
            } else {
                Token::OUTLINE
            };
            let mut border = outlined(
                sw_rect,
                CONTROL_RADIUS,
                Token::NONE,
                border_tok,
                if selected { 2.0 } else { 1.0 },
                0.0,
                reticle_z,
            );
            border.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(reticle_z, opacity);
            ctx.primitives.push(border);

            let part_node = part.hit_node(node);
            let mut sw_a11y = A11yNode::new(
                Role::RadioButton,
                format!("{} {}", desc.labels.key_light_color, idx + 1),
                sw_rect,
            )
            .selected(selected)
            .with_position_in_set(idx, KEY_LIGHT_COLOR_SWATCHES.len())
            .with_focusable(active_interactive)
            .disabled(state.disabled);
            if active_interactive {
                sw_a11y = sw_a11y.clickable();
            }
            ctx.sub_a11y.push((part_node, sw_a11y));
            if active_interactive {
                ctx.sub_hits.push(
                    HitRegion::new(part_node, CONTROL_LAYER, u32::from(fg_z), sw_rect)
                        .with_shape(Shape::Rounded {
                            radii: [CONTROL_RADIUS; 4],
                            corner_n: 2.0,
                        })
                        .with_cursor(CursorKind::Pointer),
                );
            }
        }

        let exposure_frac = (desc.exposure - LIGHT_PAD_MIN_EXPOSURE)
            / (LIGHT_PAD_MAX_EXPOSURE - LIGHT_PAD_MIN_EXPOSURE);
        let exposure_text = format!("{:.2}", desc.exposure);
        ctx.emit_slider(PadSliderSpec {
            part: LightDirectionPadPart::ExposureTrack,
            track_rect: layout.exposure_track,
            label: desc.labels.exposure,
            value_text: &exposure_text,
            frac: exposure_frac,
            val: desc.exposure,
            min_val: LIGHT_PAD_MIN_EXPOSURE,
            max_val: LIGHT_PAD_MAX_EXPOSURE,
            step: 0.05,
        });
        let env_rot_frac =
            desc.env_rotation_rad.rem_euclid(core::f32::consts::TAU) / core::f32::consts::TAU;
        let env_rot_deg = desc.env_rotation_rad.to_degrees().rem_euclid(360.0);
        let env_rot_text = format!("{env_rot_deg:.0} {}", desc.labels.unit_deg);
        ctx.emit_slider(PadSliderSpec {
            part: LightDirectionPadPart::EnvRotationTrack,
            track_rect: layout.env_rotation_track,
            label: desc.labels.env_rotation,
            value_text: &env_rot_text,
            frac: env_rot_frac,
            val: env_rot_deg,
            min_val: 0.0,
            max_val: 360.0,
            step: 1.0,
        });
        let env_int_frac = desc.env_intensity / LIGHT_PAD_MAX_ENV_INTENSITY;
        let env_int_text = format!("{:.2}", desc.env_intensity);
        ctx.emit_slider(PadSliderSpec {
            part: LightDirectionPadPart::EnvIntensityTrack,
            track_rect: layout.env_intensity_track,
            label: desc.labels.env_intensity,
            value_text: &env_int_text,
            frac: env_int_frac,
            val: desc.env_intensity,
            min_val: 0.0,
            max_val: LIGHT_PAD_MAX_ENV_INTENSITY,
            step: 0.05,
        });

        let roughness_frac = (desc.roughness - LIGHT_PAD_MIN_ROUGHNESS)
            / (LIGHT_PAD_MAX_ROUGHNESS - LIGHT_PAD_MIN_ROUGHNESS);
        let rough_text = if desc.roughness_overridden {
            format!("{:.2}", desc.roughness)
        } else {
            desc.labels.native_value.to_owned()
        };
        ctx.emit_slider(PadSliderSpec {
            part: LightDirectionPadPart::RoughnessTrack,
            track_rect: layout.roughness_track,
            label: desc.labels.roughness,
            value_text: &rough_text,
            frac: roughness_frac,
            val: desc.roughness,
            min_val: LIGHT_PAD_MIN_ROUGHNESS,
            max_val: LIGHT_PAD_MAX_ROUGHNESS,
            step: 0.01,
        });
        ctx.emit_action_button(
            LightDirectionPadPart::ClearRoughness,
            layout.clear_roughness_rect,
            desc.labels.clear_override,
            desc.roughness_overridden,
        );

        let metal_text = if desc.metallic_overridden {
            format!("{:.2}", desc.metallic)
        } else {
            desc.labels.native_value.to_owned()
        };
        ctx.emit_slider(PadSliderSpec {
            part: LightDirectionPadPart::MetallicTrack,
            track_rect: layout.metallic_track,
            label: desc.labels.metallic,
            value_text: &metal_text,
            frac: desc.metallic,
            val: desc.metallic,
            min_val: 0.0,
            max_val: 1.0,
            step: 0.01,
        });
        ctx.emit_action_button(
            LightDirectionPadPart::ClearMetallic,
            layout.clear_metallic_rect,
            desc.labels.clear_override,
            desc.metallic_overridden,
        );

        let wf_opacity_text = format!("{:.2}", desc.wireframe_opacity);
        ctx.emit_slider(PadSliderSpec {
            part: LightDirectionPadPart::WireframeOpacityTrack,
            track_rect: layout.wireframe_opacity_track,
            label: desc.labels.wireframe_opacity,
            value_text: &wf_opacity_text,
            frac: desc.wireframe_opacity,
            val: desc.wireframe_opacity,
            min_val: 0.0,
            max_val: 1.0,
            step: 0.01,
        });

        // 线框配色色板标题与 6 枚预设色块。
        let swatch_label_origin = Vec2::new(
            layout.wireframe_swatches[0].origin.x,
            layout.wireframe_swatches[0].origin.y - HEADER_HEIGHT - ITEM_GAP,
        );
        let swatch_quads = (ctx.shape)(desc.labels.wireframe_color, swatch_label_origin, 11.0);
        glyphs_with_opacity(
            &swatch_quads,
            Token::TEXT_SECONDARY,
            opacity,
            fg_z,
            ctx.primitives,
            ctx.payloads,
        );

        for (idx, rgba) in WIREFRAME_COLOR_SWATCHES.iter().enumerate() {
            let sw_rect = layout.wireframe_swatches[idx];
            let part = LightDirectionPadPart::WireframeSwatch(idx as u8);
            let selected = color_matches(desc.wireframe_color, *rgba);
            let hot = desc.hovered_part == Some(part) || desc.active_part == Some(part);

            let mut swatch_fill = surface_colored(
                sw_rect,
                CONTROL_RADIUS,
                SpanColor::Rgba(rgba_f32_to_u8(*rgba)),
                ctrl_z,
            );
            swatch_fill.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(ctrl_z, opacity);
            ctx.primitives.push(swatch_fill);

            let border_tok = if selected {
                Token::TEXT_PRIMARY
            } else if hot {
                Token::OUTLINE_STRONG
            } else {
                Token::OUTLINE
            };
            let mut border = outlined(
                sw_rect,
                CONTROL_RADIUS,
                Token::NONE,
                border_tok,
                if selected { 2.0 } else { 1.0 },
                0.0,
                reticle_z,
            );
            border.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(reticle_z, opacity);
            ctx.primitives.push(border);

            let part_node = part.hit_node(node);
            let mut sw_a11y = A11yNode::new(
                Role::RadioButton,
                format!("{} {}", desc.labels.wireframe_color, idx + 1),
                sw_rect,
            )
            .selected(selected)
            .with_position_in_set(idx, WIREFRAME_COLOR_SWATCHES.len())
            .with_focusable(active_interactive)
            .disabled(state.disabled);
            if active_interactive {
                sw_a11y = sw_a11y.clickable();
            }
            ctx.sub_a11y.push((part_node, sw_a11y));
            if active_interactive {
                ctx.sub_hits.push(
                    HitRegion::new(part_node, CONTROL_LAYER, u32::from(fg_z), sw_rect)
                        .with_shape(Shape::Rounded {
                            radii: [CONTROL_RADIUS; 4],
                            corner_n: 2.0,
                        })
                        .with_cursor(CursorKind::Pointer),
                );
            }
        }

        // 底部重置按钮行：重置光照默认 & 清除全部材质覆盖回原生材质。
        ctx.emit_action_button(
            LightDirectionPadPart::ResetLighting,
            layout.reset_lighting_rect,
            desc.labels.reset_lighting,
            true,
        );
        ctx.emit_action_button(
            LightDirectionPadPart::ResetMaterial,
            layout.reset_material_rect,
            desc.labels.reset_material,
            desc.roughness_overridden || desc.metallic_overridden,
        );
    }

    let a11y = A11yNode::new(Role::Group, desc.alt.to_owned(), rect).disabled(state.disabled);

    let mut out = WidgetOutput {
        primitives,
        payloads,
        hit: None,
        sub_hits: sub_hits.into(),
        a11y: Some(a11y),
        focusable: false,
        ..Default::default()
    }
    .with_surface(chrome);
    for entry in sub_a11y {
        out.sub_a11y.push(entry);
    }
    out
}
