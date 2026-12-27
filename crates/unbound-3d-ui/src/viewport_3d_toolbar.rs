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

pub const VIEWPORT_3D_TOOLBAR_DEFAULT_MARGIN: f32 = 12.0;

pub const VIEWPORT_3D_TOOLBAR_DEFAULT_Z: u16 = VIEWPORT_3D_DEFAULT_Z + 10;

pub const VIEWPORT_3D_TOOLBAR_BG_SUB_OFFSET: u64 = 100;

const PILL_RADIUS: f32 = 8.0;
const BUTTON_RADIUS: f32 = 4.0;
const PILL_PADDING: f32 = 4.0;
const BUTTON_HEIGHT: f32 = 28.0;
const BUTTON_GAP: f32 = 4.0;
const PILL_HEIGHT: f32 = BUTTON_HEIGHT + PILL_PADDING * 2.0;
const ACTIVE_INDICATOR_HEIGHT: f32 = 2.0;
const ACTIVE_INDICATOR_INSET_X: f32 = 6.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Viewport3DToolbarAction {
    CycleShading,
    ToggleProjection,
    ToggleGrid,
    ToggleAabb,
    ToggleTurntable,
    ResetCamera,
    FocusBounds,
    ToggleCameraInspector,
}

impl Viewport3DToolbarAction {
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

    #[must_use]
    pub const fn hit_node(self, base: u64) -> u64 {
        base.wrapping_add(self.sub_id_offset())
    }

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

#[must_use]
pub const fn shading_select_event(mode: DebugShadingMode) -> Viewport3DEvent {
    Viewport3DEvent::SetShadingMode(mode)
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Viewport3DToolbarLabels<'a> {
    pub shading_solid_lit: &'a str,
    pub shading_solid_wireframe: &'a str,
    pub shading_faceted: &'a str,
    pub shading_normals: &'a str,
    pub shading_wireframe: &'a str,
    pub shading_point_cloud: &'a str,
    pub shading_uv_checker: &'a str,
    pub shading_tangent: &'a str,
    pub shading_vertex_color: &'a str,
    pub shading_depth: &'a str,
    pub shading_overdraw: &'a str,
    pub shading_matcap: &'a str,
    pub shading_picker_label: &'a str,
    pub shading_prev: &'a str,
    pub shading_next: &'a str,
    pub projection_perspective: &'a str,
    pub projection_orthographic: &'a str,
    pub grid: &'a str,
    pub aabb: &'a str,
    pub turntable: &'a str,
    pub reset_camera: &'a str,
    pub focus_bounds: &'a str,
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
            aabb: "Bounds",
            turntable: "Spin",
            reset_camera: "Reset",
            focus_bounds: "Focus",
            camera_inspector: "Camera",
        }
    }
}

impl<'a> Viewport3DToolbarLabels<'a> {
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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Viewport3DToolbarDesc<'a> {
    pub shading_mode: DebugShadingMode,
    pub projection: ProjectionMode,
    pub show_grid: bool,
    pub show_aabb: bool,
    pub turntable_enabled: bool,
    pub camera_inspector_open: bool,
    pub shading_picker_open: bool,
    pub anchor: Viewport3DHudAnchor,
    pub margin: f32,
    pub z: u16,
    pub hovered_action: Option<Viewport3DToolbarAction>,
    pub active_action: Option<Viewport3DToolbarAction>,
    pub interactive: bool,
    pub labels: Viewport3DToolbarLabels<'a>,
    pub alt: &'a str,
}

impl Default for Viewport3DToolbarDesc<'static> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> Viewport3DToolbarDesc<'a> {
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

    #[must_use]
    pub const fn with_shading_mode(mut self, mode: DebugShadingMode) -> Self {
        self.shading_mode = mode;
        self
    }

    #[must_use]
    pub const fn with_projection(mut self, projection: ProjectionMode) -> Self {
        self.projection = projection;
        self
    }

    #[must_use]
    pub const fn with_show_grid(mut self, show_grid: bool) -> Self {
        self.show_grid = show_grid;
        self
    }

    #[must_use]
    pub const fn with_show_aabb(mut self, show_aabb: bool) -> Self {
        self.show_aabb = show_aabb;
        self
    }

    #[must_use]
    pub const fn with_turntable_enabled(mut self, enabled: bool) -> Self {
        self.turntable_enabled = enabled;
        self
    }

    #[must_use]
    pub const fn with_camera_inspector_open(mut self, open: bool) -> Self {
        self.camera_inspector_open = open;
        self
    }

    #[must_use]
    pub const fn with_shading_picker_open(mut self, open: bool) -> Self {
        self.shading_picker_open = open;
        self
    }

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

    #[must_use]
    pub const fn with_anchor(mut self, anchor: Viewport3DHudAnchor) -> Self {
        self.anchor = anchor;
        self
    }

    #[must_use]
    pub fn with_margin(mut self, margin: f32) -> Self {
        self.margin = if margin.is_finite() && margin >= 0.0 {
            margin
        } else {
            VIEWPORT_3D_TOOLBAR_DEFAULT_MARGIN
        };
        self
    }

    #[must_use]
    pub const fn with_z(mut self, z: u16) -> Self {
        self.z = z;
        self
    }

    #[must_use]
    pub const fn with_hovered_action(mut self, action: Option<Viewport3DToolbarAction>) -> Self {
        self.hovered_action = action;
        self
    }

    #[must_use]
    pub const fn with_active_action(mut self, action: Option<Viewport3DToolbarAction>) -> Self {
        self.active_action = action;
        self
    }

    #[must_use]
    pub const fn with_interactive(mut self, interactive: bool) -> Self {
        self.interactive = interactive;
        self
    }

    #[must_use]
    pub const fn with_labels(mut self, labels: Viewport3DToolbarLabels<'a>) -> Self {
        self.labels = labels;
        self
    }

    #[must_use]
    pub const fn with_alt(mut self, alt: &'a str) -> Self {
        self.alt = alt;
        self
    }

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

    #[must_use]
    pub fn button_rects(&self, host_rect: Rect) -> [Rect; 8] {
        Self::button_rects_in_pill(self.toolbar_rect(host_rect))
    }

    #[must_use]
    pub(crate) const fn action_selected(&self, action: Viewport3DToolbarAction) -> bool {
        match action {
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

#[must_use]
pub fn emit_viewport_3d_toolbar(
    node: u64,
    host_rect: Rect,
    desc: &Viewport3DToolbarDesc<'_>,
    state: ControlState,
) -> WidgetOutput {
    emit_viewport_3d_toolbar_with_shaper(node, host_rect, desc, state, |_, _, _| Vec::new())
}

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

    let chrome = SurfaceChrome::overlay(pill_rect, base_z)
        .with_node(node)
        .with_radius(PILL_RADIUS)
        .with_elevation(OverlayElevationTier::Island)
        .with_border_width(1.0)
        .with_opacity(opacity);

    let active_interactive = desc.interactive && !state.disabled;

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
