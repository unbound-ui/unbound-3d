use accesskit::Role;
use unbound_3d_core::RenderLayerMask;
use unbound_a11y::A11yNode;
use unbound_gpu::data::{GpuPayload, GpuPrimitiveInstance};
use unbound_input::{CursorKind, HitRegion, Shape};
use unbound_math::{Rect, Vec2};
use unbound_text::GlyphQuad;
use unbound_theme::Token;
use unbound_widgets::CONTROL_LAYER;
use unbound_widgets::primitive::{glyphs_with_opacity, outlined, surface};
use unbound_widgets::{ControlState, OverlayElevationTier, SurfaceChrome, WidgetOutput};

use crate::r5_inspector::R5DiagnosticSnapshot;
use crate::viewport_3d::VIEWPORT_3D_DEFAULT_Z;

pub const DEBUG_INSPECTOR_DEFAULT_WIDTH: f32 = 296.0;

pub const DEBUG_INSPECTOR_DEFAULT_Z: u16 = VIEWPORT_3D_DEFAULT_Z + 14;

pub const DEBUG_INSPECTOR_BG_SUB_OFFSET: u64 = 500;

pub const DEBUG_INSPECTOR_DROPDOWN_SUB_OFFSET: u64 = 501;

pub const DEBUG_INSPECTOR_CAPTURE_SUB_OFFSET: u64 = 502;

pub const DEBUG_INSPECTOR_LAYERS_ALL_SUB_OFFSET: u64 = 503;

pub const DEBUG_INSPECTOR_RELOAD_SUB_OFFSET: u64 = 504;

pub const DEBUG_INSPECTOR_OPTION_BASE_OFFSET: u64 = 520;

pub const DEBUG_INSPECTOR_LAYER_BASE_OFFSET: u64 = 600;

pub const DEBUG_INSPECTOR_MAX_OPTIONS: usize = 64;

const PANEL_RADIUS: f32 = 8.0;
const CONTROL_RADIUS: f32 = 4.0;
const PANEL_PADDING: f32 = 10.0;
const SECTION_GAP: f32 = 8.0;
const ITEM_GAP: f32 = 4.0;
const HEADER_HEIGHT: f32 = 18.0;
const SECTION_LABEL_HEIGHT: f32 = 14.0;
const BUTTON_HEIGHT: f32 = 24.0;
const OPTION_HEIGHT: f32 = 22.0;
const BADGE_HEIGHT: f32 = 22.0;
const DIAGNOSTIC_HEIGHT: f32 = 34.0;
const CAPTURE_BUTTON_WIDTH: f32 = 72.0;
const RELOAD_BUTTON_WIDTH: f32 = 64.0;
const ALL_BUTTON_WIDTH: f32 = 42.0;
const LAYER_COLUMNS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Viewport3DDebugInspectorLabels<'a> {
    pub title: &'a str,
    pub pass_buffer: &'a str,
    pub beauty: &'a str,
    pub capture: &'a str,
    pub layers: &'a str,
    pub layers_all: &'a str,
    pub shader_reload: &'a str,
    pub reload_now: &'a str,
    pub no_diagnostics: &'a str,
    pub badge_idle: &'a str,
    pub badge_compiling: &'a str,
    pub badge_ok: &'a str,
    pub badge_error: &'a str,
}

impl Default for Viewport3DDebugInspectorLabels<'static> {
    fn default() -> Self {
        Self {
            title: "Render Diagnostics",
            pass_buffer: "Pass Buffer",
            beauty: "Final Output",
            capture: "Capture",
            layers: "Render Layers",
            layers_all: "All",
            shader_reload: "Shader Reload",
            reload_now: "Reload",
            no_diagnostics: "No active diagnostics.",
            badge_idle: "Idle",
            badge_compiling: "Compiling",
            badge_ok: "Ready",
            badge_error: "Error",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebugBufferOption {
    pub id: String,
    pub label: String,
    pub pass_name: Option<String>,
    pub canvas_name: Option<String>,
    pub remap_label: String,
    pub array_layer: u32,
    pub array_layers: u32,
    pub inspectable: bool,
}

impl DebugBufferOption {
    #[must_use]
    pub fn beauty() -> Self {
        Self {
            id: "beauty".to_owned(),
            label: "Beauty".to_owned(),
            pass_name: None,
            canvas_name: None,
            remap_label: "RGB".to_owned(),
            array_layer: 0,
            array_layers: 1,
            inspectable: true,
        }
    }

    #[must_use]
    pub const fn is_beauty(&self) -> bool {
        self.pass_name.is_none()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebugLayerToggle {
    pub bit_index: u32,
    pub label: String,
}

impl DebugLayerToggle {
    #[must_use]
    pub fn new(bit_index: u32, label: impl Into<String>) -> Self {
        Self {
            bit_index: bit_index.min(RenderLayerMask::MAX_LAYERS - 1),
            label: label.into(),
        }
    }

    #[must_use]
    pub fn default_toggles() -> Vec<Self> {
        (0..8_u32)
            .map(|idx| Self::new(idx, format!("L{idx}")))
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShaderReloadBadgeState {
    Idle {
        watched_count: usize,
    },
    Compiling {
        pending: usize,
        watched_count: usize,
    },
    Ok {
        version: u64,
        duration_ms: Option<u64>,
        total_succeeded: u64,
    },
    Error {
        shader_id: String,
        summary: String,
        location: Option<String>,
        retained_version: u64,
        total_failed: u64,
    },
}

impl Default for ShaderReloadBadgeState {
    fn default() -> Self {
        Self::Idle { watched_count: 0 }
    }
}

impl ShaderReloadBadgeState {
    #[must_use]
    pub fn badge_text(&self) -> String {
        match self {
            Self::Idle { watched_count } => format!("Idle ({watched_count})"),
            Self::Compiling { pending, .. } => format!("Compiling ({pending})"),
            Self::Ok {
                version,
                duration_ms,
                ..
            } => match duration_ms {
                Some(ms) => format!("OK v{version} ({ms}ms)"),
                None => format!("OK v{version}"),
            },
            Self::Error {
                retained_version, ..
            } => format!("Error (v{retained_version} kept)"),
        }
    }

    #[must_use]
    pub fn localized_badge_text(&self, labels: &Viewport3DDebugInspectorLabels<'_>) -> String {
        match self {
            Self::Idle { watched_count } => format!("{} ({watched_count})", labels.badge_idle),
            Self::Compiling { pending, .. } => format!("{} ({pending})", labels.badge_compiling),
            Self::Ok {
                version,
                duration_ms,
                ..
            } => match duration_ms {
                Some(ms) => format!("{} v{version} ({ms}ms)", labels.badge_ok),
                None => format!("{} v{version}", labels.badge_ok),
            },
            Self::Error {
                retained_version, ..
            } => format!("{} (v{retained_version})", labels.badge_error),
        }
    }

    #[must_use]
    pub fn diagnostic_line(&self) -> Option<String> {
        match self {
            Self::Error {
                shader_id,
                summary,
                location,
                ..
            } => match location {
                Some(loc) if !loc.is_empty() => Some(format!("{loc}: {summary}")),
                _ => Some(format!("{shader_id}: {summary}")),
            },
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CaptureSnapshotBadge {
    pub pending_count: usize,
    pub last_summary: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DebugInspectorPart {
    DropdownTrigger,
    DropdownOption(usize),
    CaptureButton,
    LayerAllButton,
    LayerToggle(usize),
    ReloadButton,
}

impl DebugInspectorPart {
    #[must_use]
    pub const fn to_sub_offset(self) -> u64 {
        match self {
            Self::DropdownTrigger => DEBUG_INSPECTOR_DROPDOWN_SUB_OFFSET,
            Self::CaptureButton => DEBUG_INSPECTOR_CAPTURE_SUB_OFFSET,
            Self::LayerAllButton => DEBUG_INSPECTOR_LAYERS_ALL_SUB_OFFSET,
            Self::ReloadButton => DEBUG_INSPECTOR_RELOAD_SUB_OFFSET,
            Self::DropdownOption(idx) => {
                DEBUG_INSPECTOR_OPTION_BASE_OFFSET.wrapping_add(idx as u64)
            }
            Self::LayerToggle(idx) => DEBUG_INSPECTOR_LAYER_BASE_OFFSET.wrapping_add(idx as u64),
        }
    }

    #[must_use]
    pub const fn hit_node(self, base: u64) -> u64 {
        base.wrapping_add(self.to_sub_offset())
    }

    #[must_use]
    pub fn from_hit_node(
        base: u64,
        hit_node: u64,
        option_count: usize,
        layer_count: usize,
    ) -> Option<Self> {
        let offset = hit_node.wrapping_sub(base);
        match offset {
            DEBUG_INSPECTOR_DROPDOWN_SUB_OFFSET => Some(Self::DropdownTrigger),
            DEBUG_INSPECTOR_CAPTURE_SUB_OFFSET => Some(Self::CaptureButton),
            DEBUG_INSPECTOR_LAYERS_ALL_SUB_OFFSET => Some(Self::LayerAllButton),
            DEBUG_INSPECTOR_RELOAD_SUB_OFFSET => Some(Self::ReloadButton),
            _ if offset >= DEBUG_INSPECTOR_OPTION_BASE_OFFSET
                && offset
                    < DEBUG_INSPECTOR_OPTION_BASE_OFFSET
                        + option_count.min(DEBUG_INSPECTOR_MAX_OPTIONS) as u64 =>
            {
                Some(Self::DropdownOption(
                    (offset - DEBUG_INSPECTOR_OPTION_BASE_OFFSET) as usize,
                ))
            }
            _ if offset >= DEBUG_INSPECTOR_LAYER_BASE_OFFSET
                && offset
                    < DEBUG_INSPECTOR_LAYER_BASE_OFFSET
                        + layer_count.min(RenderLayerMask::MAX_LAYERS as usize) as u64 =>
            {
                Some(Self::LayerToggle(
                    (offset - DEBUG_INSPECTOR_LAYER_BASE_OFFSET) as usize,
                ))
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DebugInspectorAction {
    ToggleDropdown {
        open: bool,
    },
    SelectBeauty,
    SelectBuffer {
        index: usize,
    },
    CaptureSnapshot,
    ToggleLayerBit {
        bit_index: u32,
        mask: RenderLayerMask,
    },
    ShowAllLayers,
    TriggerShaderReload,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DebugInspectorLayout {
    pub outer: Rect,
    pub dropdown_trigger: Rect,
    pub capture_button: Rect,
    pub dropdown_options: Vec<Rect>,
    pub layers_all_button: Rect,
    pub layer_buttons: Vec<Rect>,
    pub reload_badge: Rect,
    pub reload_button: Rect,
    pub diagnostic_box: Option<Rect>,
    pub content_height: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Viewport3DDebugInspectorPanel {
    pub buffer_options: Vec<DebugBufferOption>,
    pub selected_buffer_index: usize,
    pub dropdown_open: bool,
    pub layer_toggles: Vec<DebugLayerToggle>,
    pub layer_visibility_mask: RenderLayerMask,
    pub reload_badge: ShaderReloadBadgeState,
    pub capture_badge: CaptureSnapshotBadge,
    pub hovered_part: Option<DebugInspectorPart>,
    pub labels: Viewport3DDebugInspectorLabels<'static>,
    pub z: u16,
    pub interactive: bool,
    pub alt: &'static str,
}

impl Default for Viewport3DDebugInspectorPanel {
    fn default() -> Self {
        Self::new()
    }
}

impl Viewport3DDebugInspectorPanel {
    #[must_use]
    pub fn new() -> Self {
        Self {
            buffer_options: vec![DebugBufferOption::beauty()],
            selected_buffer_index: 0,
            dropdown_open: false,
            layer_toggles: DebugLayerToggle::default_toggles(),
            layer_visibility_mask: RenderLayerMask::ALL,
            reload_badge: ShaderReloadBadgeState::default(),
            capture_badge: CaptureSnapshotBadge::default(),
            hovered_part: None,
            labels: Viewport3DDebugInspectorLabels::default(),
            z: DEBUG_INSPECTOR_DEFAULT_Z,
            interactive: true,
            alt: "3D Viewport Debug Inspector",
        }
    }

    #[must_use]
    pub fn with_buffer_options(mut self, mut options: Vec<DebugBufferOption>) -> Self {
        if options.first().is_none_or(|first| !first.is_beauty()) {
            options.insert(0, DebugBufferOption::beauty());
        }
        options.truncate(DEBUG_INSPECTOR_MAX_OPTIONS);
        self.buffer_options = options;
        if self.selected_buffer_index >= self.buffer_options.len() {
            self.selected_buffer_index = 0;
        }
        self
    }

    #[must_use]
    pub fn with_r5_diagnostic_snapshot(mut self, snapshot: &R5DiagnosticSnapshot) -> Self {
        let options = snapshot.build_debug_buffer_options();
        self = self.with_buffer_options(options);
        if let Some(active_view) = snapshot.active_view
            && let Some(index) = self.buffer_options.iter().position(|opt| {
                R5DiagnosticSnapshot::find_view_for_buffer_option(opt) == Some(active_view)
            })
        {
            self.selected_buffer_index = index;
        }
        self
    }

    #[must_use]
    pub fn with_layer_toggles(mut self, toggles: Vec<DebugLayerToggle>) -> Self {
        self.layer_toggles = toggles;
        self
    }

    #[must_use]
    pub const fn with_layer_visibility_mask(mut self, mask: RenderLayerMask) -> Self {
        self.layer_visibility_mask = mask;
        self
    }

    #[must_use]
    pub fn with_reload_badge(mut self, badge: ShaderReloadBadgeState) -> Self {
        self.reload_badge = badge;
        self
    }

    #[must_use]
    pub fn with_capture_badge(mut self, badge: CaptureSnapshotBadge) -> Self {
        self.capture_badge = badge;
        self
    }

    #[must_use]
    pub const fn with_z(mut self, z: u16) -> Self {
        self.z = z;
        self
    }

    #[must_use]
    pub const fn with_interactive(mut self, interactive: bool) -> Self {
        self.interactive = interactive;
        self
    }

    #[must_use]
    pub fn selected_buffer(&self) -> Option<&DebugBufferOption> {
        self.buffer_options.get(self.selected_buffer_index)
    }

    #[must_use]
    pub fn compute_layout(&self, rect: Rect) -> DebugInspectorLayout {
        let ox = if rect.origin.x.is_finite() {
            rect.origin.x
        } else {
            0.0
        };
        let oy = if rect.origin.y.is_finite() {
            rect.origin.y
        } else {
            0.0
        };
        let width = if rect.size.x.is_finite() && rect.size.x > 0.0 {
            rect.size.x
        } else {
            DEBUG_INSPECTOR_DEFAULT_WIDTH
        };
        let inner_x = ox + PANEL_PADDING;
        let inner_w = (width - PANEL_PADDING * 2.0).max(40.0);

        let mut cursor_y = oy + PANEL_PADDING + HEADER_HEIGHT + SECTION_GAP;

        cursor_y += SECTION_LABEL_HEIGHT + ITEM_GAP;
        let capture_w = CAPTURE_BUTTON_WIDTH.min(inner_w * 0.35);
        let dropdown_w = (inner_w - capture_w - ITEM_GAP).max(40.0);
        let dropdown_trigger = Rect::new(inner_x, cursor_y, dropdown_w, BUTTON_HEIGHT);
        let capture_button = Rect::new(
            inner_x + dropdown_w + ITEM_GAP,
            cursor_y,
            capture_w,
            BUTTON_HEIGHT,
        );
        cursor_y += BUTTON_HEIGHT + ITEM_GAP;

        let mut dropdown_options = Vec::new();
        if self.dropdown_open {
            for _ in self.buffer_options.iter().take(DEBUG_INSPECTOR_MAX_OPTIONS) {
                dropdown_options.push(Rect::new(inner_x, cursor_y, inner_w, OPTION_HEIGHT));
                cursor_y += OPTION_HEIGHT + 2.0;
            }
        }
        if self.capture_badge.last_summary.is_some() || self.capture_badge.pending_count > 0 {
            cursor_y += SECTION_LABEL_HEIGHT + 2.0;
        }
        cursor_y += SECTION_GAP;

        let layers_all_button = Rect::new(
            inner_x + inner_w - ALL_BUTTON_WIDTH,
            cursor_y - 2.0,
            ALL_BUTTON_WIDTH,
            18.0,
        );
        cursor_y += SECTION_LABEL_HEIGHT + ITEM_GAP;

        let cols = if self
            .layer_toggles
            .iter()
            .any(|toggle| toggle.label.chars().count() > 4)
        {
            2
        } else {
            LAYER_COLUMNS.max(1)
        };
        let col_w = ((inner_w - ITEM_GAP * (cols - 1) as f32) / cols as f32).max(20.0);
        let mut layer_buttons = Vec::with_capacity(self.layer_toggles.len());
        for (idx, _) in self.layer_toggles.iter().enumerate() {
            let col = idx % cols;
            let row = idx / cols;
            let bx = inner_x + col as f32 * (col_w + ITEM_GAP);
            let by = cursor_y + row as f32 * (BUTTON_HEIGHT + ITEM_GAP);
            layer_buttons.push(Rect::new(bx, by, col_w, BUTTON_HEIGHT));
        }
        let layer_rows = self.layer_toggles.len().div_ceil(cols);
        if layer_rows > 0 {
            cursor_y += layer_rows as f32 * (BUTTON_HEIGHT + ITEM_GAP);
        }
        cursor_y += SECTION_GAP;

        cursor_y += SECTION_LABEL_HEIGHT + ITEM_GAP;
        let reload_w = RELOAD_BUTTON_WIDTH.min(inner_w * 0.35);
        let badge_w = (inner_w - reload_w - ITEM_GAP).max(40.0);
        let reload_badge = Rect::new(inner_x, cursor_y, badge_w, BADGE_HEIGHT);
        let reload_button = Rect::new(
            inner_x + badge_w + ITEM_GAP,
            cursor_y,
            reload_w,
            BADGE_HEIGHT,
        );
        cursor_y += BADGE_HEIGHT + ITEM_GAP;

        let diagnostic_box = if self.reload_badge.diagnostic_line().is_some() {
            let box_rect = Rect::new(inner_x, cursor_y, inner_w, DIAGNOSTIC_HEIGHT);
            cursor_y += DIAGNOSTIC_HEIGHT + ITEM_GAP;
            Some(box_rect)
        } else {
            None
        };

        let content_height =
            (cursor_y - oy + PANEL_PADDING).max(HEADER_HEIGHT + PANEL_PADDING * 2.0);
        let outer_h = if rect.size.y.is_finite() && rect.size.y > 0.0 {
            rect.size.y.max(content_height)
        } else {
            content_height
        };
        let outer = Rect::new(ox, oy, width, outer_h);

        DebugInspectorLayout {
            outer,
            dropdown_trigger,
            capture_button,
            dropdown_options,
            layers_all_button,
            layer_buttons,
            reload_badge,
            reload_button,
            diagnostic_box,
            content_height,
        }
    }

    pub fn handle_hit(&mut self, base_node_id: u64, hit_node: u64) -> Option<DebugInspectorAction> {
        let part = DebugInspectorPart::from_hit_node(
            base_node_id,
            hit_node,
            self.buffer_options.len(),
            self.layer_toggles.len(),
        )?;
        match part {
            DebugInspectorPart::DropdownTrigger => {
                self.dropdown_open = !self.dropdown_open;
                Some(DebugInspectorAction::ToggleDropdown {
                    open: self.dropdown_open,
                })
            }
            DebugInspectorPart::DropdownOption(idx) => {
                let opt = self.buffer_options.get(idx)?;
                self.selected_buffer_index = idx;
                self.dropdown_open = false;
                if opt.is_beauty() {
                    Some(DebugInspectorAction::SelectBeauty)
                } else {
                    Some(DebugInspectorAction::SelectBuffer { index: idx })
                }
            }
            DebugInspectorPart::CaptureButton => Some(DebugInspectorAction::CaptureSnapshot),
            DebugInspectorPart::LayerAllButton => {
                self.layer_visibility_mask = RenderLayerMask::ALL;
                Some(DebugInspectorAction::ShowAllLayers)
            }
            DebugInspectorPart::LayerToggle(idx) => {
                let toggle = self.layer_toggles.get(idx)?;
                let bit = RenderLayerMask::from_layer_index(toggle.bit_index)?;
                let next_raw = self.layer_visibility_mask.raw() ^ bit.raw();
                self.layer_visibility_mask = RenderLayerMask::from_raw(next_raw);
                Some(DebugInspectorAction::ToggleLayerBit {
                    bit_index: toggle.bit_index,
                    mask: self.layer_visibility_mask,
                })
            }
            DebugInspectorPart::ReloadButton => Some(DebugInspectorAction::TriggerShaderReload),
        }
    }

    #[must_use]
    pub fn emit(&self, node_id: u64, rect: Rect, state: ControlState) -> WidgetOutput {
        emit_viewport_3d_debug_panel(node_id, rect, self, state)
    }

    #[must_use]
    pub fn emit_with_shaper<F>(
        &self,
        node_id: u64,
        rect: Rect,
        state: ControlState,
        shape_text: F,
    ) -> WidgetOutput
    where
        F: FnMut(&str, Vec2, f32) -> Vec<GlyphQuad>,
    {
        emit_viewport_3d_debug_panel_with_shaper(node_id, rect, self, state, shape_text)
    }
}

#[must_use]
pub fn emit_viewport_3d_debug_panel(
    node_id: u64,
    rect: Rect,
    panel: &Viewport3DDebugInspectorPanel,
    state: ControlState,
) -> WidgetOutput {
    emit_viewport_3d_debug_panel_with_shaper(node_id, rect, panel, state, |_, _, _| Vec::new())
}

#[must_use]
pub fn emit_viewport_3d_debug_panel_with_shaper<F>(
    node_id: u64,
    rect: Rect,
    panel: &Viewport3DDebugInspectorPanel,
    state: ControlState,
    mut shape_text: F,
) -> WidgetOutput
where
    F: FnMut(&str, Vec2, f32) -> Vec<GlyphQuad>,
{
    let layout = panel.compute_layout(rect);
    let opacity = if state.disabled { 0.45 } else { 1.0 };
    let active_interactive = panel.interactive && !state.disabled;

    let mut primitives: Vec<GpuPrimitiveInstance> = Vec::new();
    let mut payloads: Vec<GpuPayload> = Vec::new();
    let mut sub_hits: Vec<HitRegion> = Vec::new();
    let base_z = panel.z;
    let ctrl_z = base_z.saturating_add(1);
    let fg_z = base_z.saturating_add(2);
    let text_z = base_z.saturating_add(3);
    let popup_z = base_z.saturating_add(4);

    let chrome = SurfaceChrome::overlay(layout.outer, base_z)
        .with_node(node_id)
        .with_radius(PANEL_RADIUS)
        .with_elevation(OverlayElevationTier::Island)
        .with_border_width(1.0)
        .with_opacity(opacity);

    let title_pos = Vec2::new(
        layout.outer.origin.x + PANEL_PADDING,
        layout.outer.origin.y + PANEL_PADDING + 2.0,
    );
    let title_glyphs = shape_text(panel.labels.title, title_pos, 13.0);
    glyphs_with_opacity(
        &title_glyphs,
        Token::TEXT_PRIMARY,
        opacity,
        text_z,
        &mut primitives,
        &mut payloads,
    );

    let pass_label_pos = Vec2::new(
        layout.dropdown_trigger.origin.x,
        layout.dropdown_trigger.origin.y - SECTION_LABEL_HEIGHT - ITEM_GAP,
    );
    let pass_label_glyphs = shape_text(panel.labels.pass_buffer, pass_label_pos, 11.0);
    glyphs_with_opacity(
        &pass_label_glyphs,
        Token::TEXT_SECONDARY,
        opacity,
        text_z,
        &mut primitives,
        &mut payloads,
    );

    let dropdown_hovered = panel.hovered_part == Some(DebugInspectorPart::DropdownTrigger);
    let dropdown_fill = if panel.dropdown_open {
        Token::PRIMARY_SOFT
    } else if dropdown_hovered {
        Token::HOVER
    } else {
        Token::SURFACE_SUNKEN
    };
    let dropdown_border = if panel.dropdown_open {
        Token::PRIMARY
    } else if dropdown_hovered {
        Token::OUTLINE_STRONG
    } else {
        Token::OUTLINE
    };
    let mut dropdown_bg = outlined(
        layout.dropdown_trigger,
        CONTROL_RADIUS,
        dropdown_fill,
        dropdown_border,
        1.0,
        0.0,
        ctrl_z,
    );
    dropdown_bg.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(ctrl_z, opacity);
    primitives.push(dropdown_bg);

    let selected_label = panel.selected_buffer().map_or(panel.labels.beauty, |opt| {
        if opt.is_beauty() {
            panel.labels.beauty
        } else {
            opt.label.as_str()
        }
    });
    let dropdown_glyphs = shape_text(
        selected_label,
        Vec2::new(
            layout.dropdown_trigger.origin.x + 8.0,
            layout.dropdown_trigger.origin.y + 5.0,
        ),
        11.5,
    );
    glyphs_with_opacity(
        &dropdown_glyphs,
        Token::TEXT_PRIMARY,
        opacity,
        text_z,
        &mut primitives,
        &mut payloads,
    );

    let capture_hovered = panel.hovered_part == Some(DebugInspectorPart::CaptureButton);
    let mut capture_bg = outlined(
        layout.capture_button,
        CONTROL_RADIUS,
        if capture_hovered {
            Token::HOVER
        } else {
            Token::SURFACE_SUNKEN
        },
        if capture_hovered {
            Token::OUTLINE_STRONG
        } else {
            Token::OUTLINE
        },
        1.0,
        0.0,
        ctrl_z,
    );
    capture_bg.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(ctrl_z, opacity);
    primitives.push(capture_bg);
    let capture_glyphs = shape_text(
        panel.labels.capture,
        Vec2::new(
            layout.capture_button.origin.x + 8.0,
            layout.capture_button.origin.y + 5.0,
        ),
        11.5,
    );
    glyphs_with_opacity(
        &capture_glyphs,
        Token::TEXT_PRIMARY,
        opacity,
        text_z,
        &mut primitives,
        &mut payloads,
    );

    if active_interactive {
        sub_hits.push(
            HitRegion::new(
                DebugInspectorPart::DropdownTrigger.hit_node(node_id),
                CONTROL_LAYER,
                u32::from(ctrl_z),
                layout.dropdown_trigger,
            )
            .with_shape(Shape::Rounded {
                radii: [CONTROL_RADIUS; 4],
                corner_n: 2.0,
            })
            .with_cursor(CursorKind::Pointer),
        );
        sub_hits.push(
            HitRegion::new(
                DebugInspectorPart::CaptureButton.hit_node(node_id),
                CONTROL_LAYER,
                u32::from(ctrl_z),
                layout.capture_button,
            )
            .with_shape(Shape::Rounded {
                radii: [CONTROL_RADIUS; 4],
                corner_n: 2.0,
            })
            .with_cursor(CursorKind::Pointer),
        );
    }

    for (idx, opt_rect) in layout.dropdown_options.iter().enumerate() {
        let Some(opt) = panel.buffer_options.get(idx) else {
            continue;
        };
        let is_selected = idx == panel.selected_buffer_index;
        let is_hovered = panel.hovered_part == Some(DebugInspectorPart::DropdownOption(idx));
        let fill = if is_selected {
            Token::PRIMARY_SOFT
        } else if is_hovered {
            Token::HOVER
        } else {
            Token::SURFACE
        };
        let mut opt_bg = surface(*opt_rect, CONTROL_RADIUS, fill, fg_z);
        opt_bg.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(fg_z, opacity);
        primitives.push(opt_bg);

        let text_token = if opt.inspectable {
            Token::TEXT_PRIMARY
        } else {
            Token::TEXT_SECONDARY
        };
        let opt_label = if opt.is_beauty() {
            panel.labels.beauty
        } else {
            opt.label.as_str()
        };
        let opt_glyphs = shape_text(
            opt_label,
            Vec2::new(opt_rect.origin.x + 8.0, opt_rect.origin.y + 4.0),
            11.0,
        );
        glyphs_with_opacity(
            &opt_glyphs,
            text_token,
            opacity,
            popup_z,
            &mut primitives,
            &mut payloads,
        );
        if active_interactive && opt.inspectable {
            sub_hits.push(
                HitRegion::new(
                    DebugInspectorPart::DropdownOption(idx).hit_node(node_id),
                    CONTROL_LAYER,
                    u32::from(popup_z),
                    *opt_rect,
                )
                .with_shape(Shape::Rounded {
                    radii: [CONTROL_RADIUS; 4],
                    corner_n: 2.0,
                })
                .with_cursor(CursorKind::Pointer),
            );
        }
    }

    let layers_label_pos = Vec2::new(
        layout.outer.origin.x + PANEL_PADDING,
        layout.layers_all_button.origin.y + 2.0,
    );
    let layers_label_glyphs = shape_text(panel.labels.layers, layers_label_pos, 11.0);
    glyphs_with_opacity(
        &layers_label_glyphs,
        Token::TEXT_SECONDARY,
        opacity,
        text_z,
        &mut primitives,
        &mut payloads,
    );

    let all_active = panel.layer_visibility_mask == RenderLayerMask::ALL;
    let mut all_bg = outlined(
        layout.layers_all_button,
        CONTROL_RADIUS,
        if all_active {
            Token::PRIMARY_SOFT
        } else {
            Token::SURFACE_SUNKEN
        },
        if all_active {
            Token::PRIMARY
        } else {
            Token::OUTLINE
        },
        1.0,
        0.0,
        ctrl_z,
    );
    all_bg.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(ctrl_z, opacity);
    primitives.push(all_bg);
    let all_glyphs = shape_text(
        panel.labels.layers_all,
        Vec2::new(
            layout.layers_all_button.origin.x + 6.0,
            layout.layers_all_button.origin.y + 2.0,
        ),
        10.5,
    );
    glyphs_with_opacity(
        &all_glyphs,
        Token::TEXT_PRIMARY,
        opacity,
        text_z,
        &mut primitives,
        &mut payloads,
    );
    if active_interactive {
        sub_hits.push(
            HitRegion::new(
                DebugInspectorPart::LayerAllButton.hit_node(node_id),
                CONTROL_LAYER,
                u32::from(ctrl_z),
                layout.layers_all_button,
            )
            .with_shape(Shape::Rounded {
                radii: [CONTROL_RADIUS; 4],
                corner_n: 2.0,
            })
            .with_cursor(CursorKind::Pointer),
        );
    }

    for (idx, btn_rect) in layout.layer_buttons.iter().enumerate() {
        let Some(toggle) = panel.layer_toggles.get(idx) else {
            continue;
        };
        let enabled = RenderLayerMask::from_layer_index(toggle.bit_index)
            .is_some_and(|bit| panel.layer_visibility_mask.intersects(bit));
        let hovered = panel.hovered_part == Some(DebugInspectorPart::LayerToggle(idx));
        let (fill, border) = if enabled {
            (Token::PRIMARY_SOFT, Token::PRIMARY)
        } else if hovered {
            (Token::HOVER, Token::OUTLINE_STRONG)
        } else {
            (Token::SURFACE_SUNKEN, Token::OUTLINE)
        };
        let mut btn_bg = outlined(*btn_rect, CONTROL_RADIUS, fill, border, 1.0, 0.0, ctrl_z);
        btn_bg.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(ctrl_z, opacity);
        primitives.push(btn_bg);

        let clipped_label = clip_panel_label(&toggle.label, (btn_rect.size.x - 12.0).max(16.0));
        let btn_glyphs = shape_text(
            &clipped_label,
            Vec2::new(btn_rect.origin.x + 6.0, btn_rect.origin.y + 5.0),
            10.5,
        );
        glyphs_with_opacity(
            &btn_glyphs,
            if enabled {
                Token::TEXT_PRIMARY
            } else {
                Token::TEXT_SECONDARY
            },
            opacity,
            text_z,
            &mut primitives,
            &mut payloads,
        );
        if active_interactive {
            sub_hits.push(
                HitRegion::new(
                    DebugInspectorPart::LayerToggle(idx).hit_node(node_id),
                    CONTROL_LAYER,
                    u32::from(ctrl_z),
                    *btn_rect,
                )
                .with_shape(Shape::Rounded {
                    radii: [CONTROL_RADIUS; 4],
                    corner_n: 2.0,
                })
                .with_cursor(CursorKind::Pointer),
            );
        }
    }

    let reload_label_pos = Vec2::new(
        layout.reload_badge.origin.x,
        layout.reload_badge.origin.y - SECTION_LABEL_HEIGHT - ITEM_GAP,
    );
    let reload_label_glyphs = shape_text(panel.labels.shader_reload, reload_label_pos, 11.0);
    glyphs_with_opacity(
        &reload_label_glyphs,
        Token::TEXT_SECONDARY,
        opacity,
        text_z,
        &mut primitives,
        &mut payloads,
    );

    let (badge_fill, badge_border, badge_text_token) = match &panel.reload_badge {
        ShaderReloadBadgeState::Idle { .. } => {
            (Token::SURFACE_SUNKEN, Token::OUTLINE, Token::TEXT_SECONDARY)
        }
        ShaderReloadBadgeState::Compiling { .. } => {
            (Token::SURFACE_SUNKEN, Token::WARNING, Token::WARNING)
        }
        ShaderReloadBadgeState::Ok { .. } => {
            (Token::SURFACE_SUNKEN, Token::SUCCESS, Token::SUCCESS)
        }
        ShaderReloadBadgeState::Error { .. } => (Token::SURFACE_SUNKEN, Token::ERROR, Token::ERROR),
    };
    let mut badge_bg = outlined(
        layout.reload_badge,
        CONTROL_RADIUS,
        badge_fill,
        badge_border,
        1.0,
        0.0,
        ctrl_z,
    );
    badge_bg.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(ctrl_z, opacity);
    primitives.push(badge_bg);

    let badge_text = panel.reload_badge.localized_badge_text(&panel.labels);
    let badge_glyphs = shape_text(
        &badge_text,
        Vec2::new(
            layout.reload_badge.origin.x + 8.0,
            layout.reload_badge.origin.y + 4.0,
        ),
        10.5,
    );
    glyphs_with_opacity(
        &badge_glyphs,
        badge_text_token,
        opacity,
        text_z,
        &mut primitives,
        &mut payloads,
    );

    let reload_hovered = panel.hovered_part == Some(DebugInspectorPart::ReloadButton);
    let mut reload_bg = outlined(
        layout.reload_button,
        CONTROL_RADIUS,
        if reload_hovered {
            Token::HOVER
        } else {
            Token::SURFACE_SUNKEN
        },
        if reload_hovered {
            Token::OUTLINE_STRONG
        } else {
            Token::OUTLINE
        },
        1.0,
        0.0,
        ctrl_z,
    );
    reload_bg.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(ctrl_z, opacity);
    primitives.push(reload_bg);
    let reload_btn_glyphs = shape_text(
        panel.labels.reload_now,
        Vec2::new(
            layout.reload_button.origin.x + 8.0,
            layout.reload_button.origin.y + 4.0,
        ),
        11.0,
    );
    glyphs_with_opacity(
        &reload_btn_glyphs,
        Token::TEXT_PRIMARY,
        opacity,
        text_z,
        &mut primitives,
        &mut payloads,
    );
    if active_interactive {
        sub_hits.push(
            HitRegion::new(
                DebugInspectorPart::ReloadButton.hit_node(node_id),
                CONTROL_LAYER,
                u32::from(ctrl_z),
                layout.reload_button,
            )
            .with_shape(Shape::Rounded {
                radii: [CONTROL_RADIUS; 4],
                corner_n: 2.0,
            })
            .with_cursor(CursorKind::Pointer),
        );
    }

    if let (Some(diag_rect), Some(diag_line)) =
        (layout.diagnostic_box, panel.reload_badge.diagnostic_line())
    {
        let mut diag_bg = outlined(
            diag_rect,
            CONTROL_RADIUS,
            Token::SURFACE_SUNKEN,
            Token::ERROR,
            1.0,
            0.0,
            ctrl_z,
        );
        diag_bg.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(ctrl_z, opacity);
        primitives.push(diag_bg);
        let diag_glyphs = shape_text(
            &diag_line,
            Vec2::new(diag_rect.origin.x + 6.0, diag_rect.origin.y + 5.0),
            10.0,
        );
        glyphs_with_opacity(
            &diag_glyphs,
            Token::TEXT_PRIMARY,
            opacity,
            text_z,
            &mut primitives,
            &mut payloads,
        );
    }

    let a11y_label = format!(
        "{} ({selected_label}, Layers: 0x{:X}, Reload: {badge_text})",
        panel.alt,
        panel.layer_visibility_mask.raw()
    );
    let mut a11y = A11yNode::new(Role::Region, a11y_label, layout.outer).disabled(state.disabled);
    if active_interactive {
        a11y = a11y.clickable();
    }

    WidgetOutput {
        primitives,
        payloads,
        hit: active_interactive.then(|| {
            HitRegion::new(
                node_id.wrapping_add(DEBUG_INSPECTOR_BG_SUB_OFFSET),
                CONTROL_LAYER,
                u32::from(base_z),
                layout.outer,
            )
            .with_shape(Shape::Rounded {
                radii: [PANEL_RADIUS; 4],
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

fn clip_panel_label(text: &str, max_width: f32) -> String {
    if max_width <= 0.0 || text.is_empty() {
        return String::new();
    }
    let char_w = |c: char| if c.is_ascii() { 6.2 } else { 11.2 };
    let total_w: f32 = text.chars().map(char_w).sum();
    if total_w <= max_width {
        return text.to_owned();
    }
    let ellipsis_w = 8.0;
    if max_width <= ellipsis_w {
        return "…".to_owned();
    }
    let mut acc = 0.0;
    let mut out = String::new();
    for ch in text.chars() {
        let w = char_w(ch);
        if acc + w + ellipsis_w > max_width {
            break;
        }
        out.push(ch);
        acc += w;
    }
    out.push('…');
    out
}
