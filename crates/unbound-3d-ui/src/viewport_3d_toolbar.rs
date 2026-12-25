//! Floating 3D viewport toolbar widget (`Viewport3DToolbar`).
//!
//! Provides a compact Fluent 2 floating pill with 7 high-frequency 3D viewport actions:
//! - Cycle shading mode (`SolidLit` -> `SolidWithWireframe` -> `Faceted` -> `Normals` -> `Wireframe` -> `PointCloud`)
//! - Toggle projection (`Perspective` / `Orthographic`)
//! - Toggle ground grid
//! - Toggle AABB wireframe
//! - Toggle turntable rotation
//! - Reset camera
//! - Focus scene bounds
//!
//! Can be attached declaratively to `Viewport3DDesc` or emitted standalone via
//! [`emit_viewport_3d_toolbar`] / [`emit_viewport_3d_toolbar_with_shaper`].

use accesskit::Role;
use unbound_3d_core::{DebugShadingMode, ProjectionMode};
use unbound_a11y::A11yNode;
use unbound_gpu::data::{GpuPayload, GpuPrimitiveInstance, PrimType, SubElement};
use unbound_input::{CursorKind, HitRegion, Shape};
use unbound_math::{Rect, Vec2};
use unbound_text::GlyphQuad;
use unbound_theme::Token;

use crate::viewport_3d::{
    VIEWPORT_3D_DEFAULT_Z, Viewport3DEvent, Viewport3DHudAnchor, anchor_hud_rect, normalize_zero,
};
use unbound_widgets::CONTROL_LAYER;
use unbound_widgets::primitive::{glyphs_with_opacity, instance, surface};
use unbound_widgets::{ControlState, OverlayElevationTier, SurfaceChrome, WidgetOutput};

/// Default inset margin from the host viewport edges in logical pixels.
pub const VIEWPORT_3D_TOOLBAR_DEFAULT_MARGIN: f32 = 12.0;

/// Default draw-order key for the floating toolbar (above the 3D surface).
pub const VIEWPORT_3D_TOOLBAR_DEFAULT_Z: u16 = VIEWPORT_3D_DEFAULT_Z + 10;

/// Sub-node offset for the toolbar pill container background hit region.
pub const VIEWPORT_3D_TOOLBAR_BG_SUB_OFFSET: u64 = 100;

const PILL_RADIUS: f32 = 8.0;
const BUTTON_RADIUS: f32 = 4.0;
const PILL_PADDING: f32 = 4.0;
const BUTTON_HEIGHT: f32 = 28.0;
const BUTTON_GAP: f32 = 4.0;
const PILL_HEIGHT: f32 = BUTTON_HEIGHT + PILL_PADDING * 2.0;
const ACTIVE_INDICATOR_HEIGHT: f32 = 2.0;
const ACTIVE_INDICATOR_INSET_X: f32 = 6.0;

/// Interactive actions exposed by [`Viewport3DToolbarDesc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Viewport3DToolbarAction {
    /// Cycle through [`DebugShadingMode`] variants.
    CycleShading,
    /// Toggle between [`ProjectionMode::Perspective`] and [`ProjectionMode::Orthographic`].
    ToggleProjection,
    /// Toggle ground reference grid visibility.
    ToggleGrid,
    /// Toggle AABB wireframe visibility.
    ToggleAabb,
    /// Toggle automatic turntable rotation.
    ToggleTurntable,
    /// Reset the camera to its default pose.
    ResetCamera,
    /// Focus the camera on the active scene bounds.
    FocusBounds,
    /// 切换相机检视器面板的展开/折叠状态。
    ToggleCameraInspector,
}

impl Viewport3DToolbarAction {
    /// 按从左到右展示顺序排列的全部 8 项工具栏动作。
    pub const ALL: [Self; 8] = [
        Self::CycleShading,
        Self::ToggleProjection,
        Self::ToggleGrid,
        Self::ToggleAabb,
        Self::ToggleTurntable,
        Self::ResetCamera,
        Self::FocusBounds,
        Self::ToggleCameraInspector,
    ];

    /// 叠加到工具栏基节点键上的确定性子节点偏移（`101..=108`）。
    ///
    /// 与 [`crate::GizmoAxis`]（`1..=6`）及 [`crate::Viewport3DStatsOverlayDesc`]（`201`）完全不重叠。
    #[must_use]
    pub const fn sub_id_offset(self) -> u64 {
        match self {
            Self::CycleShading => 101,
            Self::ToggleProjection => 102,
            Self::ToggleGrid => 103,
            Self::ToggleAabb => 104,
            Self::ToggleTurntable => 105,
            Self::ResetCamera => 106,
            Self::FocusBounds => 107,
            Self::ToggleCameraInspector => 108,
        }
    }

    /// Computes the deterministic sub-hit node id for this action under `base`.
    #[must_use]
    pub const fn hit_node(self, base: u64) -> u64 {
        base.wrapping_add(self.sub_id_offset())
    }

    /// Resolves a sub-hit node id back to a [`Viewport3DToolbarAction`] for `base`.
    #[must_use]
    pub const fn from_hit_node(base: u64, hit_node: u64) -> Option<Self> {
        match hit_node.wrapping_sub(base) {
            101 => Some(Self::CycleShading),
            102 => Some(Self::ToggleProjection),
            103 => Some(Self::ToggleGrid),
            104 => Some(Self::ToggleAabb),
            105 => Some(Self::ToggleTurntable),
            106 => Some(Self::ResetCamera),
            107 => Some(Self::FocusBounds),
            108 => Some(Self::ToggleCameraInspector),
            _ => None,
        }
    }

    #[must_use]
    const fn default_button_width(self) -> f32 {
        match self {
            Self::CycleShading => 58.0,
            Self::ToggleProjection => 48.0,
            Self::ToggleGrid => 42.0,
            Self::ToggleAabb => 44.0,
            Self::ToggleTurntable => 44.0,
            Self::ResetCamera => 46.0,
            Self::FocusBounds => 46.0,
            Self::ToggleCameraInspector => 52.0,
        }
    }
}

/// 按工具栏顺序在全部 12 种 [`DebugShadingMode`] 间循环切换。
#[must_use]
pub const fn cycle_shading_mode(current: DebugShadingMode) -> DebugShadingMode {
    match current {
        DebugShadingMode::SolidLit => DebugShadingMode::SolidWithWireframe,
        DebugShadingMode::SolidWithWireframe => DebugShadingMode::Wireframe,
        DebugShadingMode::Wireframe => DebugShadingMode::Normals,
        DebugShadingMode::Normals => DebugShadingMode::PointCloud,
        DebugShadingMode::PointCloud => DebugShadingMode::Faceted,
        DebugShadingMode::Faceted => DebugShadingMode::UvChecker,
        DebugShadingMode::UvChecker => DebugShadingMode::Tangent,
        DebugShadingMode::Tangent => DebugShadingMode::VertexColor,
        DebugShadingMode::VertexColor => DebugShadingMode::Depth,
        DebugShadingMode::Depth => DebugShadingMode::Overdraw,
        DebugShadingMode::Overdraw => DebugShadingMode::MatCap,
        DebugShadingMode::MatCap => DebugShadingMode::SolidLit,
    }
}

/// 按工具栏顺序反向切换至上一种 [`DebugShadingMode`]。
#[must_use]
pub const fn cycle_shading_mode_prev(current: DebugShadingMode) -> DebugShadingMode {
    match current {
        DebugShadingMode::SolidLit => DebugShadingMode::MatCap,
        DebugShadingMode::SolidWithWireframe => DebugShadingMode::SolidLit,
        DebugShadingMode::Wireframe => DebugShadingMode::SolidWithWireframe,
        DebugShadingMode::Normals => DebugShadingMode::Wireframe,
        DebugShadingMode::PointCloud => DebugShadingMode::Normals,
        DebugShadingMode::Faceted => DebugShadingMode::PointCloud,
        DebugShadingMode::UvChecker => DebugShadingMode::Faceted,
        DebugShadingMode::Tangent => DebugShadingMode::UvChecker,
        DebugShadingMode::VertexColor => DebugShadingMode::Tangent,
        DebugShadingMode::Depth => DebugShadingMode::VertexColor,
        DebugShadingMode::Overdraw => DebugShadingMode::Depth,
        DebugShadingMode::MatCap => DebugShadingMode::Overdraw,
    }
}

/// 生成直选指定调试着色模式的 [`Viewport3DEvent`]。
#[must_use]
pub const fn shading_select_event(mode: DebugShadingMode) -> Viewport3DEvent {
    Viewport3DEvent::SetShadingMode(mode)
}

/// Maps a [`Viewport3DToolbarAction`] and current shading mode to a [`Viewport3DEvent`].
#[must_use]
pub const fn toolbar_action_to_event(
    action: Viewport3DToolbarAction,
    current_shading: DebugShadingMode,
) -> Viewport3DEvent {
    match action {
        Viewport3DToolbarAction::CycleShading => {
            Viewport3DEvent::SetShadingMode(cycle_shading_mode(current_shading))
        }
        Viewport3DToolbarAction::ToggleProjection => Viewport3DEvent::ToggleProjection,
        Viewport3DToolbarAction::ToggleGrid => Viewport3DEvent::ToggleGrid,
        Viewport3DToolbarAction::ToggleAabb => Viewport3DEvent::ToggleAabb,
        Viewport3DToolbarAction::ToggleTurntable => Viewport3DEvent::ToggleTurntable,
        Viewport3DToolbarAction::ResetCamera => Viewport3DEvent::ResetCamera,
        Viewport3DToolbarAction::FocusBounds => Viewport3DEvent::FocusBounds,
        Viewport3DToolbarAction::ToggleCameraInspector => Viewport3DEvent::ToggleCameraInspector,
    }
}

/// 工具栏可自定义展示文案（默认英文，完整覆盖 12 种 [`DebugShadingMode`]）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Viewport3DToolbarLabels<'a> {
    /// `SolidLit` 模式标签。
    pub shading_solid_lit: &'a str,
    /// `SolidWithWireframe` 模式标签。
    pub shading_solid_wireframe: &'a str,
    /// `Faceted` 模式标签。
    pub shading_faceted: &'a str,
    /// `Normals` 模式标签。
    pub shading_normals: &'a str,
    /// `Wireframe` 模式标签。
    pub shading_wireframe: &'a str,
    /// `PointCloud` 模式标签。
    pub shading_point_cloud: &'a str,
    /// `UvChecker` 模式标签。
    pub shading_uv_checker: &'a str,
    /// `Tangent` 模式标签。
    pub shading_tangent: &'a str,
    /// `VertexColor` 模式标签。
    pub shading_vertex_color: &'a str,
    /// `Depth` 模式标签。
    pub shading_depth: &'a str,
    /// `Overdraw` 模式标签。
    pub shading_overdraw: &'a str,
    /// `MatCap` 模式标签。
    pub shading_matcap: &'a str,
    /// 着色模式选择入口无障碍提示。
    pub shading_picker_label: &'a str,
    /// 上一种着色模式步进按钮标签。
    pub shading_prev: &'a str,
    /// 下一种着色模式步进按钮标签。
    pub shading_next: &'a str,
    /// `Perspective` 投影标签。
    pub projection_perspective: &'a str,
    /// `Orthographic` 投影标签。
    pub projection_orthographic: &'a str,
    /// 地面网格切换标签。
    pub grid: &'a str,
    /// AABB 包围盒框线切换标签。
    pub aabb: &'a str,
    /// 自动旋转切换标签。
    pub turntable: &'a str,
    /// 重置相机按钮标签。
    pub reset_camera: &'a str,
    /// 聚焦包围盒按钮标签。
    pub focus_bounds: &'a str,
    /// 相机检视器折叠入口按钮标签。
    pub camera_inspector: &'a str,
}

impl Default for Viewport3DToolbarLabels<'static> {
    fn default() -> Self {
        Self {
            shading_solid_lit: "Lit",
            shading_solid_wireframe: "Lit+Wire",
            shading_faceted: "Faceted",
            shading_normals: "Normals",
            shading_wireframe: "Wire",
            shading_point_cloud: "Points",
            shading_uv_checker: "UV",
            shading_tangent: "Tangent",
            shading_vertex_color: "VColor",
            shading_depth: "Depth",
            shading_overdraw: "Overdraw",
            shading_matcap: "MatCap",
            shading_picker_label: "Shading Mode",
            shading_prev: "Previous Shading",
            shading_next: "Next Shading",
            projection_perspective: "Persp",
            projection_orthographic: "Ortho",
            grid: "Grid",
            aabb: "AABB",
            turntable: "Spin",
            reset_camera: "Reset",
            focus_bounds: "Focus",
            camera_inspector: "Camera",
        }
    }
}

impl<'a> Viewport3DToolbarLabels<'a> {
    /// 返回指定 [`DebugShadingMode`] 对应的显示标签。
    #[must_use]
    pub const fn shading_label(&self, mode: DebugShadingMode) -> &'a str {
        match mode {
            DebugShadingMode::SolidLit => self.shading_solid_lit,
            DebugShadingMode::SolidWithWireframe => self.shading_solid_wireframe,
            DebugShadingMode::Faceted => self.shading_faceted,
            DebugShadingMode::Normals => self.shading_normals,
            DebugShadingMode::Wireframe => self.shading_wireframe,
            DebugShadingMode::PointCloud => self.shading_point_cloud,
            DebugShadingMode::UvChecker => self.shading_uv_checker,
            DebugShadingMode::Tangent => self.shading_tangent,
            DebugShadingMode::VertexColor => self.shading_vertex_color,
            DebugShadingMode::Depth => self.shading_depth,
            DebugShadingMode::Overdraw => self.shading_overdraw,
            DebugShadingMode::MatCap => self.shading_matcap,
        }
    }

    #[must_use]
    const fn projection_label(&self, mode: ProjectionMode) -> &'a str {
        match mode {
            ProjectionMode::Perspective => self.projection_perspective,
            ProjectionMode::Orthographic => self.projection_orthographic,
        }
    }
}

/// Descriptor for the floating [`Viewport3DToolbar`] HUD widget.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Viewport3DToolbarDesc<'a> {
    /// Current mesh shading mode.
    pub shading_mode: DebugShadingMode,
    /// Current camera projection mode.
    pub projection: ProjectionMode,
    /// Whether ground grid is active.
    pub show_grid: bool,
    /// Whether AABB wireframe is active.
    pub show_aabb: bool,
    /// Whether automatic turntable rotation is active.
    pub turntable_enabled: bool,
    /// 相机检视器面板当前是否展开（用于反映第 8 项工具栏按钮的选中态）。
    pub camera_inspector_open: bool,
    /// 着色模式直选弹层当前是否展开（仅弹层展开时着色入口呈现激活态，避免 BG-05 误导高亮）。
    pub shading_picker_open: bool,
    /// Anchor position inside the host viewport rectangle (default `TopLeft`).
    pub anchor: Viewport3DHudAnchor,
    /// Inset margin from host edges in logical pixels (default `12.0`).
    pub margin: f32,
    /// Base draw-order key (default `VIEWPORT_3D_DEFAULT_Z + 10`).
    pub z: u16,
    /// Currently hovered toolbar action, if any.
    pub hovered_action: Option<Viewport3DToolbarAction>,
    /// Currently pressed toolbar action, if any.
    pub active_action: Option<Viewport3DToolbarAction>,
    /// Whether interactive hit regions are emitted.
    pub interactive: bool,
    /// Customizable English/localized button labels.
    pub labels: Viewport3DToolbarLabels<'a>,
    /// Accessibility label for the toolbar container.
    pub alt: &'a str,
}

impl Default for Viewport3DToolbarDesc<'static> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> Viewport3DToolbarDesc<'a> {
    /// Creates a toolbar descriptor with default state and English labels.
    #[must_use]
    pub fn new() -> Self {
        Self {
            shading_mode: DebugShadingMode::SolidLit,
            projection: ProjectionMode::Perspective,
            show_grid: true,
            show_aabb: false,
            turntable_enabled: false,
            camera_inspector_open: false,
            shading_picker_open: false,
            anchor: Viewport3DHudAnchor::TopLeft,
            margin: VIEWPORT_3D_TOOLBAR_DEFAULT_MARGIN,
            z: VIEWPORT_3D_TOOLBAR_DEFAULT_Z,
            hovered_action: None,
            active_action: None,
            interactive: true,
            labels: Viewport3DToolbarLabels::default(),
            alt: "3D Viewport Toolbar",
        }
    }

    /// Sets the displayed shading mode.
    #[must_use]
    pub const fn with_shading_mode(mut self, mode: DebugShadingMode) -> Self {
        self.shading_mode = mode;
        self
    }

    /// Sets the displayed projection mode.
    #[must_use]
    pub const fn with_projection(mut self, projection: ProjectionMode) -> Self {
        self.projection = projection;
        self
    }

    /// Sets the active toggle state for the ground grid button.
    #[must_use]
    pub const fn with_show_grid(mut self, show_grid: bool) -> Self {
        self.show_grid = show_grid;
        self
    }

    /// Sets the active toggle state for the AABB wireframe button.
    #[must_use]
    pub const fn with_show_aabb(mut self, show_aabb: bool) -> Self {
        self.show_aabb = show_aabb;
        self
    }

    /// Sets the active toggle state for the turntable button.
    #[must_use]
    pub const fn with_turntable_enabled(mut self, enabled: bool) -> Self {
        self.turntable_enabled = enabled;
        self
    }

    /// 设置相机检视器折叠入口按钮的选中态。
    #[must_use]
    pub const fn with_camera_inspector_open(mut self, open: bool) -> Self {
        self.camera_inspector_open = open;
        self
    }

    /// 设置着色模式直选弹层的展开状态（仅展开时高亮着色入口）。
    #[must_use]
    pub const fn with_shading_picker_open(mut self, open: bool) -> Self {
        self.shading_picker_open = open;
        self
    }

    /// 返回全部 12 种调试着色模式的 `(模式, 本地化标签, 是否当前选中)` 列表，供 `Select` / `MenuFlyout` 直选使用。
    #[must_use]
    pub fn shading_options(&self) -> [(DebugShadingMode, &'a str, bool); 12] {
        let mut out = [(DebugShadingMode::SolidLit, "", false); 12];
        for (idx, mode) in DebugShadingMode::ALL.iter().enumerate() {
            out[idx] = (
                *mode,
                self.labels.shading_label(*mode),
                *mode == self.shading_mode,
            );
        }
        out
    }

    /// Sets the anchor position inside the host viewport.
    #[must_use]
    pub const fn with_anchor(mut self, anchor: Viewport3DHudAnchor) -> Self {
        self.anchor = anchor;
        self
    }

    /// Sets the inset margin from the host viewport edges.
    #[must_use]
    pub fn with_margin(mut self, margin: f32) -> Self {
        self.margin = if margin.is_finite() && margin >= 0.0 {
            margin
        } else {
            VIEWPORT_3D_TOOLBAR_DEFAULT_MARGIN
        };
        self
    }

    /// Sets the base draw-order key.
    #[must_use]
    pub const fn with_z(mut self, z: u16) -> Self {
        self.z = z;
        self
    }

    /// Sets the hovered action for hover feedback.
    #[must_use]
    pub const fn with_hovered_action(mut self, action: Option<Viewport3DToolbarAction>) -> Self {
        self.hovered_action = action;
        self
    }

    /// Sets the pressed/active action for press feedback.
    #[must_use]
    pub const fn with_active_action(mut self, action: Option<Viewport3DToolbarAction>) -> Self {
        self.active_action = action;
        self
    }

    /// Enables or disables interactive hit regions.
    #[must_use]
    pub const fn with_interactive(mut self, interactive: bool) -> Self {
        self.interactive = interactive;
        self
    }

    /// Sets custom display labels (for i18n customization).
    #[must_use]
    pub const fn with_labels(mut self, labels: Viewport3DToolbarLabels<'a>) -> Self {
        self.labels = labels;
        self
    }

    /// Sets the accessibility label.
    #[must_use]
    pub const fn with_alt(mut self, alt: &'a str) -> Self {
        self.alt = alt;
        self
    }

    /// Computes the full floating pill bounding rectangle inside `host_rect`.
    #[must_use]
    pub fn toolbar_rect(&self, host_rect: Rect) -> Rect {
        let margin = if self.margin.is_finite() && self.margin >= 0.0 {
            normalize_zero(self.margin)
        } else {
            VIEWPORT_3D_TOOLBAR_DEFAULT_MARGIN
        };
        let total_btn_w: f32 = Viewport3DToolbarAction::ALL
            .iter()
            .map(|a| a.default_button_width())
            .sum();
        let natural_w = PILL_PADDING * 2.0
            + total_btn_w
            + BUTTON_GAP * (Viewport3DToolbarAction::ALL.len() as f32 - 1.0);
        let safe_host_w = if host_rect.width().is_finite() && host_rect.width() > 0.0 {
            host_rect.width()
        } else {
            0.0
        };
        let max_w = (safe_host_w - margin * 2.0).max(0.0);
        let pill_w = natural_w.min(max_w);
        anchor_hud_rect(
            host_rect,
            Vec2::new(pill_w, PILL_HEIGHT),
            self.anchor,
            margin,
        )
    }

    /// 复用已计算的工具栏外框矩形推导 8 个按钮矩形，避免单帧重复计算外框尺寸。
    #[must_use]
    pub fn button_rects_in_pill(pill: Rect) -> [Rect; 8] {
        let ox = if pill.origin.x.is_finite() {
            normalize_zero(pill.origin.x)
        } else {
            0.0
        };
        let oy = if pill.origin.y.is_finite() {
            normalize_zero(pill.origin.y)
        } else {
            0.0
        };
        let pill_w = if pill.width().is_finite() && pill.width() > 0.0 {
            pill.width()
        } else {
            0.0
        };
        let pill_h = if pill.height().is_finite() && pill.height() > 0.0 {
            pill.height()
        } else {
            0.0
        };
        if pill_w <= 0.0 || pill_h <= 0.0 {
            return [Rect::new(ox, oy, 0.0, 0.0); 8];
        }

        let pad_x = PILL_PADDING.min(pill_w * 0.5);
        let pad_y = PILL_PADDING.min(pill_h * 0.5);
        let inner_w = (pill_w - pad_x * 2.0).max(0.0);
        let btn_h = BUTTON_HEIGHT.min((pill_h - pad_y * 2.0).max(0.0));
        if inner_w <= 0.0 || btn_h <= 0.0 {
            return [Rect::new(
                normalize_zero(ox + pad_x),
                normalize_zero(oy + pad_y),
                0.0,
                0.0,
            ); 8];
        }

        let count = Viewport3DToolbarAction::ALL.len() as f32;
        let gap_count = count - 1.0;
        let gaps_w = BUTTON_GAP * gap_count;
        let natural_btn_w: f32 = Viewport3DToolbarAction::ALL
            .iter()
            .map(|a| a.default_button_width())
            .sum();

        let mut rects = [Rect::ZERO; 8];
        let btn_y = normalize_zero(oy + pad_y);
        let right_edge = ox + pill_w - pad_x;

        if inner_w >= gaps_w + count * 12.0 {
            let scale = ((inner_w - gaps_w) / natural_btn_w.max(1.0)).clamp(0.25, 1.0);
            let mut cursor_x = ox + pad_x;
            for (idx, action) in Viewport3DToolbarAction::ALL.iter().enumerate() {
                let remaining = (right_edge - cursor_x).max(0.0);
                let w = (action.default_button_width() * scale)
                    .max(12.0)
                    .min(remaining);
                rects[idx] = Rect::new(
                    normalize_zero(cursor_x),
                    btn_y,
                    normalize_zero(w),
                    normalize_zero(btn_h),
                );
                cursor_x += w + BUTTON_GAP;
            }
        } else {
            // 极窄视口下按比例同步压缩间距与按钮宽度，确保 8 枚按钮严格落在 pill 内且互不重叠。
            let total_natural = natural_btn_w + gaps_w;
            let ratio = (inner_w / total_natural.max(1.0)).clamp(0.0, 1.0);
            let gap = BUTTON_GAP * ratio;
            let mut cursor_x = ox + pad_x;
            for (idx, action) in Viewport3DToolbarAction::ALL.iter().enumerate() {
                let remaining = (right_edge - cursor_x).max(0.0);
                let w = (action.default_button_width() * ratio).min(remaining);
                rects[idx] = Rect::new(
                    normalize_zero(cursor_x),
                    btn_y,
                    normalize_zero(w),
                    normalize_zero(btn_h),
                );
                cursor_x = (cursor_x + w + gap).min(right_edge);
            }
        }
        rects
    }

    /// 按 [`Viewport3DToolbarAction::ALL`] 顺序计算 8 个按钮的布局矩形。
    #[must_use]
    pub fn button_rects(&self, host_rect: Rect) -> [Rect; 8] {
        Self::button_rects_in_pill(self.toolbar_rect(host_rect))
    }

    #[must_use]
    pub(crate) const fn action_selected(&self, action: Viewport3DToolbarAction) -> bool {
        match action {
            // 仅当直选弹层打开时高亮着色入口，避免非默认着色模式被误读为二元开关态（BG-05）。
            Viewport3DToolbarAction::CycleShading => self.shading_picker_open,
            Viewport3DToolbarAction::ToggleProjection => {
                matches!(self.projection, ProjectionMode::Orthographic)
            }
            Viewport3DToolbarAction::ToggleGrid => self.show_grid,
            Viewport3DToolbarAction::ToggleAabb => self.show_aabb,
            Viewport3DToolbarAction::ToggleTurntable => self.turntable_enabled,
            Viewport3DToolbarAction::ToggleCameraInspector => self.camera_inspector_open,
            Viewport3DToolbarAction::ResetCamera | Viewport3DToolbarAction::FocusBounds => false,
        }
    }

    #[must_use]
    const fn action_label(&self, action: Viewport3DToolbarAction) -> &'a str {
        match action {
            Viewport3DToolbarAction::CycleShading => self.labels.shading_label(self.shading_mode),
            Viewport3DToolbarAction::ToggleProjection => {
                self.labels.projection_label(self.projection)
            }
            Viewport3DToolbarAction::ToggleGrid => self.labels.grid,
            Viewport3DToolbarAction::ToggleAabb => self.labels.aabb,
            Viewport3DToolbarAction::ToggleTurntable => self.labels.turntable,
            Viewport3DToolbarAction::ResetCamera => self.labels.reset_camera,
            Viewport3DToolbarAction::FocusBounds => self.labels.focus_bounds,
            Viewport3DToolbarAction::ToggleCameraInspector => self.labels.camera_inspector,
        }
    }
}

/// Emits primitives and hit regions for [`Viewport3DToolbarDesc`] without text glyph shaping.
#[must_use]
pub fn emit_viewport_3d_toolbar(
    node: u64,
    host_rect: Rect,
    desc: &Viewport3DToolbarDesc<'_>,
    state: ControlState,
) -> WidgetOutput {
    emit_viewport_3d_toolbar_with_shaper(node, host_rect, desc, state, |_, _, _| Vec::new())
}

/// Emits primitives and hit regions for [`Viewport3DToolbarDesc`] with a custom text shaper.
#[must_use]
pub fn emit_viewport_3d_toolbar_with_shaper<F>(
    node: u64,
    host_rect: Rect,
    desc: &Viewport3DToolbarDesc<'_>,
    state: ControlState,
    mut shape: F,
) -> WidgetOutput
where
    F: FnMut(&str, Vec2, f32) -> Vec<GlyphQuad>,
{
    let valid_host = host_rect.origin.x.is_finite()
        && host_rect.origin.y.is_finite()
        && host_rect.size.x.is_finite()
        && host_rect.size.y.is_finite()
        && host_rect.size.x > 4.0
        && host_rect.size.y > 4.0;
    if !valid_host {
        return WidgetOutput::default();
    }

    let opacity = if state.disabled { 0.45 } else { 1.0 };
    let pill_rect = desc.toolbar_rect(host_rect);
    if !pill_rect.width().is_finite()
        || !pill_rect.height().is_finite()
        || pill_rect.width() <= 4.0
        || pill_rect.height() <= 4.0
    {
        return WidgetOutput::default();
    }
    let btn_rects = Viewport3DToolbarDesc::button_rects_in_pill(pill_rect);
    let base_z = desc.z;
    let btn_z = base_z.saturating_add(1);
    let text_z = base_z.saturating_add(2);

    let mut primitives = Vec::with_capacity(16);
    let mut payloads: Vec<GpuPayload> = Vec::new();
    let mut sub_hits = Vec::with_capacity(9);

    // 浮层底板统一经 `SurfaceChrome::overlay` 解析（8dp 圆角、1px 描边与 Island 20dp 海拔阴影）。
    let chrome = SurfaceChrome::overlay(pill_rect, base_z)
        .with_node(node)
        .with_radius(PILL_RADIUS)
        .with_elevation(OverlayElevationTier::Island)
        .with_border_width(1.0)
        .with_opacity(opacity);

    let active_interactive = desc.interactive && !state.disabled;

    // Background hit region blocks underlying viewport orbit/pan even on pill padding/gaps.
    let bg_hit = active_interactive.then(|| {
        HitRegion::new(
            node.wrapping_add(VIEWPORT_3D_TOOLBAR_BG_SUB_OFFSET),
            CONTROL_LAYER,
            u32::from(base_z),
            pill_rect,
        )
        .with_shape(Shape::Rounded {
            radii: [PILL_RADIUS; 4],
            corner_n: 2.0,
        })
        .with_cursor(CursorKind::Default)
    });
    if let Some(ref hit) = bg_hit {
        sub_hits.push(hit.clone());
    }

    for (idx, action) in Viewport3DToolbarAction::ALL.iter().enumerate() {
        let btn_rect = btn_rects[idx];
        let selected = desc.action_selected(*action);
        let hovered = desc.hovered_action == Some(*action);
        let active = desc.active_action == Some(*action);
        // 选中态采用 `Token::PRIMARY_SOFT` 柔底 + 2px 底部 `Token::PRIMARY` 激活条，
        // 非选中态保持幽灵透明底（悬停显现 `Token::HOVER`），严守单浮层单主 CTA 约束。
        let (fill, text_tok) = if selected {
            (Token::PRIMARY_SOFT, Token::TEXT_PRIMARY)
        } else if active {
            (Token::PRESSED, Token::TEXT_PRIMARY)
        } else if hovered {
            (Token::HOVER, Token::TEXT_PRIMARY)
        } else {
            (Token::NONE, Token::TEXT_PRIMARY)
        };
        if fill != Token::NONE {
            let mut bg = instance(
                btn_rect,
                [BUTTON_RADIUS; 4],
                fill,
                Token::NONE,
                0.0,
                0.0,
                PrimType::RoundedRect,
                SubElement::Background,
                btn_z,
            );
            bg.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(btn_z, opacity);
            primitives.push(bg);
        }
        if selected {
            let bar_w = (btn_rect.width() - ACTIVE_INDICATOR_INSET_X * 2.0).max(4.0);
            let bar_rect = Rect::new(
                btn_rect.origin.x + (btn_rect.width() - bar_w) * 0.5,
                btn_rect.max().y - ACTIVE_INDICATOR_HEIGHT,
                bar_w,
                ACTIVE_INDICATOR_HEIGHT,
            );
            let mut indicator = surface(
                bar_rect,
                ACTIVE_INDICATOR_HEIGHT * 0.5,
                Token::PRIMARY,
                text_z,
            );
            indicator.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(text_z, opacity);
            primitives.push(indicator);
        }

        let label = desc.action_label(*action);
        let font_size = 11.0;
        let est_w = (label.chars().count() as f32 * 6.0).min((btn_rect.width() - 6.0).max(0.0));
        let text_origin = Vec2::new(
            btn_rect.origin.x + ((btn_rect.width() - est_w) * 0.5).max(3.0),
            btn_rect.origin.y + (btn_rect.height() - font_size * 1.2) * 0.5,
        );
        let quads = shape(label, text_origin, font_size);
        glyphs_with_opacity(
            &quads,
            text_tok,
            opacity,
            text_z,
            &mut primitives,
            &mut payloads,
        );

        if active_interactive {
            sub_hits.push(
                HitRegion::new(
                    action.hit_node(node),
                    CONTROL_LAYER,
                    u32::from(btn_z),
                    btn_rect,
                )
                .with_shape(Shape::Rounded {
                    radii: [BUTTON_RADIUS; 4],
                    corner_n: 2.0,
                })
                .with_cursor(CursorKind::Pointer),
            );
        }
    }

    let mut a11y =
        A11yNode::new(Role::Toolbar, desc.alt.to_owned(), pill_rect).disabled(state.disabled);
    if active_interactive {
        a11y = a11y.clickable();
    }

    WidgetOutput {
        primitives,
        payloads,
        hit: active_interactive.then(|| {
            HitRegion::new(node, CONTROL_LAYER, u32::from(base_z), pill_rect)
                .with_shape(Shape::Rounded {
                    radii: [PILL_RADIUS; 4],
                    corner_n: 2.0,
                })
                .with_cursor(CursorKind::Default)
        }),
        sub_hits: sub_hits.into(),
        a11y: Some(a11y),
        focusable: false,
        ..Default::default()
    }
    .with_surface(chrome)
}
