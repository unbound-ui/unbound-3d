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
use unbound_widgets::{ControlState, WidgetOutput};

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
}

impl LightDirectionPadPart {
    /// 返回确定性子节点偏移量（`1..=13`）。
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
        }
    }
}

/// 独立 [`LightDirectionPad3D`] 光照与环境参数面板描述符。
#[derive(Debug, Clone, PartialEq)]
pub struct LightDirectionPad3DDesc<'a> {
    /// 世界空间主方向光方向向量（指向光源）。
    pub key_light_dir: [f32; 3],
    /// HDR 色调映射前曝光系数（`0.1..=4.0`）。
    pub exposure: f32,
    /// IBL 环境光绕世界上轴旋转角度（弧度，`0..=2π`）。
    pub env_rotation_rad: f32,
    /// IBL 环境光整体亮度倍率（`0.0..=3.0`）。
    pub env_intensity: f32,
    /// 可选材质调试覆盖粗糙度（`0.04..=1.0`）。
    pub roughness: f32,
    /// 可选材质调试覆盖金属度（`0.0..=1.0`）。
    pub metallic: f32,
    /// 线框高亮 RGBA 颜色。
    pub wireframe_color: [f32; 4],
    /// 线框透明度倍率（`0.0..=1.0`）。
    pub wireframe_opacity: f32,
    /// 是否显示半球板下方的曝光/IBL 与可选材质控件（默认 `true`）。
    pub show_material_controls: bool,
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
            exposure: lighting
                .exposure
                .clamp(LIGHT_PAD_MIN_EXPOSURE, LIGHT_PAD_MAX_EXPOSURE),
            env_rotation_rad: env_rotation_rad.rem_euclid(core::f32::consts::TAU),
            env_intensity: env_intensity.clamp(0.0, LIGHT_PAD_MAX_ENV_INTENSITY),
            roughness: display
                .roughness_override
                .unwrap_or(0.45)
                .clamp(LIGHT_PAD_MIN_ROUGHNESS, LIGHT_PAD_MAX_ROUGHNESS),
            metallic: display.metallic_override.unwrap_or(0.0).clamp(0.0, 1.0),
            wireframe_color: display.wireframe_color,
            wireframe_opacity: display.wireframe_opacity.clamp(0.0, 1.0),
            show_material_controls: true,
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

    /// 设置金属度覆盖值。
    #[must_use]
    pub fn with_metallic(mut self, metallic: f32) -> Self {
        if metallic.is_finite() {
            self.metallic = metallic.clamp(0.0, 1.0);
        }
        self
    }

    /// 设置是否显示伴生参数控件。
    #[must_use]
    pub const fn with_show_material_controls(mut self, show: bool) -> Self {
        self.show_material_controls = show;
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
        if self.show_material_controls {
            h += SECTION_GAP
                + SLIDER_ROW_HEIGHT * 6.0
                + ITEM_GAP * 5.0
                + SECTION_GAP
                + HEADER_HEIGHT
                + ITEM_GAP
                + SWATCH_ROW_HEIGHT;
        }
        h
    }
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
    let exposure_track = slider_track(y);
    y += SLIDER_ROW_HEIGHT + ITEM_GAP;
    let env_rotation_track = slider_track(y);
    y += SLIDER_ROW_HEIGHT + ITEM_GAP;
    let env_intensity_track = slider_track(y);
    y += SLIDER_ROW_HEIGHT + ITEM_GAP;
    let roughness_track = slider_track(y);
    y += SLIDER_ROW_HEIGHT + ITEM_GAP;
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
    if !desc.show_material_controls && part != LightDirectionPadPart::HemispherePad {
        return None;
    }
    let layout = compute_light_pad_layout(rect, desc);
    match part {
        LightDirectionPadPart::HemispherePad => Some(Viewport3DEvent::SetKeyLightDir(
            hemisphere_point_to_light_dir(pointer_pos, layout.pad_rect),
        )),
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

    let mut primitives = Vec::with_capacity(48);
    let mut payloads: Vec<GpuPayload> = Vec::new();
    let mut sub_hits = Vec::with_capacity(13);

    // Outer panel container.
    let mut panel = outlined(
        rect,
        PANEL_RADIUS,
        Token::SURFACE_RAISED,
        Token::OUTLINE,
        1.0,
        0.0,
        base_z,
    );
    panel.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(base_z, opacity);
    primitives.push(panel);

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
    if active_interactive {
        sub_hits.push(
            HitRegion::new(
                LightDirectionPadPart::HemispherePad.hit_node(node),
                CONTROL_LAYER,
                u32::from(fg_z),
                pad_rect,
            )
            .with_shape(Shape::Rounded {
                radii: [radius; 4],
                corner_n: 2.0,
            })
            .with_cursor(CursorKind::Grab),
        );
    }

    // 2. Companion surface material parameter controls.
    if desc.show_material_controls {
        let mut emit_slider = |part: LightDirectionPadPart,
                               track_rect: Rect,
                               label: &str,
                               value_text: &str,
                               frac: f32| {
            let label_origin = Vec2::new(track_rect.origin.x, track_rect.origin.y - 16.0);
            let label_quads = shape(label, label_origin, 11.0);
            glyphs_with_opacity(
                &label_quads,
                Token::TEXT_SECONDARY,
                opacity,
                fg_z,
                &mut primitives,
                &mut payloads,
            );
            let value_origin = Vec2::new(
                track_rect.origin.x + track_rect.size.x - 36.0,
                track_rect.origin.y - 16.0,
            );
            let value_quads = shape(value_text, value_origin, 11.0);
            glyphs_with_opacity(
                &value_quads,
                Token::TEXT_PRIMARY,
                opacity,
                fg_z,
                &mut primitives,
                &mut payloads,
            );

            let clamped = frac.clamp(0.0, 1.0);
            let bar_y = track_rect.origin.y + (track_rect.size.y - TRACK_HEIGHT) * 0.5;
            let bar_rect = Rect::new(track_rect.origin.x, bar_y, track_rect.size.x, TRACK_HEIGHT);
            let mut bg = surface(bar_rect, TRACK_HEIGHT * 0.5, Token::CONTROL_TRACK, ctrl_z);
            bg.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(ctrl_z, opacity);
            primitives.push(bg);

            let fill_w = track_rect.size.x * clamped;
            if fill_w > 0.5 {
                let fill_rect = Rect::new(track_rect.origin.x, bar_y, fill_w, TRACK_HEIGHT);
                let mut fill = surface(fill_rect, TRACK_HEIGHT * 0.5, Token::ACCENT, reticle_z);
                fill.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(reticle_z, opacity);
                primitives.push(fill);
            }

            let hot = desc.hovered_part == Some(part) || desc.active_part == Some(part);
            let thumb_r = if hot {
                THUMB_DIAMETER * 0.5 + 1.0
            } else {
                THUMB_DIAMETER * 0.5
            };
            let thumb_cx = track_rect.origin.x + track_rect.size.x * clamped;
            let thumb_cy = track_rect.origin.y + track_rect.size.y * 0.5;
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
                fg_z,
            );
            thumb.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(fg_z, opacity);
            primitives.push(thumb);

            if active_interactive {
                sub_hits.push(
                    HitRegion::new(
                        part.hit_node(node),
                        CONTROL_LAYER,
                        u32::from(fg_z),
                        track_rect,
                    )
                    .with_shape(Shape::Rect)
                    .with_cursor(CursorKind::Pointer),
                );
            }
        };

        let exposure_frac = (desc.exposure - LIGHT_PAD_MIN_EXPOSURE)
            / (LIGHT_PAD_MAX_EXPOSURE - LIGHT_PAD_MIN_EXPOSURE);
        emit_slider(
            LightDirectionPadPart::ExposureTrack,
            layout.exposure_track,
            desc.labels.exposure,
            &format!("{:.2}", desc.exposure),
            exposure_frac,
        );
        let env_rot_frac =
            desc.env_rotation_rad.rem_euclid(core::f32::consts::TAU) / core::f32::consts::TAU;
        let env_rot_deg = desc.env_rotation_rad.to_degrees().rem_euclid(360.0);
        emit_slider(
            LightDirectionPadPart::EnvRotationTrack,
            layout.env_rotation_track,
            desc.labels.env_rotation,
            &format!("{env_rot_deg:.0} deg"),
            env_rot_frac,
        );
        let env_int_frac = desc.env_intensity / LIGHT_PAD_MAX_ENV_INTENSITY;
        emit_slider(
            LightDirectionPadPart::EnvIntensityTrack,
            layout.env_intensity_track,
            desc.labels.env_intensity,
            &format!("{:.2}", desc.env_intensity),
            env_int_frac,
        );

        let roughness_frac = (desc.roughness - LIGHT_PAD_MIN_ROUGHNESS)
            / (LIGHT_PAD_MAX_ROUGHNESS - LIGHT_PAD_MIN_ROUGHNESS);
        emit_slider(
            LightDirectionPadPart::RoughnessTrack,
            layout.roughness_track,
            desc.labels.roughness,
            &format!("{:.2}", desc.roughness),
            roughness_frac,
        );
        emit_slider(
            LightDirectionPadPart::MetallicTrack,
            layout.metallic_track,
            desc.labels.metallic,
            &format!("{:.2}", desc.metallic),
            desc.metallic,
        );
        emit_slider(
            LightDirectionPadPart::WireframeOpacityTrack,
            layout.wireframe_opacity_track,
            desc.labels.wireframe_opacity,
            &format!("{:.2}", desc.wireframe_opacity),
            desc.wireframe_opacity,
        );

        // 线框配色色板标题与 6 枚预设色块。
        let swatch_label_origin = Vec2::new(
            layout.wireframe_swatches[0].origin.x,
            layout.wireframe_swatches[0].origin.y - HEADER_HEIGHT - ITEM_GAP,
        );
        let swatch_quads = shape(desc.labels.wireframe_color, swatch_label_origin, 11.0);
        glyphs_with_opacity(
            &swatch_quads,
            Token::TEXT_SECONDARY,
            opacity,
            fg_z,
            &mut primitives,
            &mut payloads,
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
            primitives.push(swatch_fill);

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
            primitives.push(border);

            if active_interactive {
                sub_hits.push(
                    HitRegion::new(part.hit_node(node), CONTROL_LAYER, u32::from(fg_z), sw_rect)
                        .with_shape(Shape::Rounded {
                            radii: [CONTROL_RADIUS; 4],
                            corner_n: 2.0,
                        })
                        .with_cursor(CursorKind::Pointer),
                );
            }
        }
    }

    let a11y = A11yNode::new(Role::Group, desc.alt.to_owned(), rect).disabled(state.disabled);

    WidgetOutput {
        primitives,
        payloads,
        hit: None,
        sub_hits: sub_hits.into(),
        a11y: Some(a11y),
        focusable: false,
        ..Default::default()
    }
}
