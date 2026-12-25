//! 3D viewport corner statistics overlay widget (`Viewport3DStatsOverlay`).
//!
//! Displays vertex count, triangle count, bounding-box dimensions, dynamic render scale,
//! and active projection mode. Automatically collapses into a compact clickable badge
//! when the host viewport width drops below [`Viewport3DStatsOverlayDesc::collapse_width`],
//! and honors explicit user expand/collapse overrides.

use accesskit::Role;
use core::fmt::Write as _;
use unbound_3d_core::ProjectionMode;
use unbound_a11y::A11yNode;
use unbound_gpu::data::{GpuPayload, GpuPrimitiveInstance, PrimType, SubElement};
use unbound_input::{CursorKind, HitRegion, Shape};
use unbound_math::{Rect, Vec2};
use unbound_text::GlyphQuad;
use unbound_theme::Token;

use crate::viewport_3d::{
    VIEWPORT_3D_DEFAULT_Z, Viewport3DHudAnchor, anchor_hud_rect, normalize_zero,
};
use unbound_widgets::CONTROL_LAYER;
use unbound_widgets::primitive::{glyphs_with_opacity, instance};
use unbound_widgets::{ControlState, OverlayElevationTier, SurfaceChrome, WidgetOutput};

/// Default viewport width threshold below which the stats overlay auto-collapses.
pub const VIEWPORT_3D_STATS_DEFAULT_COLLAPSE_WIDTH: f32 = 420.0;

/// Default inset margin from the host viewport edges in logical pixels.
pub const VIEWPORT_3D_STATS_DEFAULT_MARGIN: f32 = 12.0;

/// Default draw-order key for the stats overlay (above the 3D surface).
pub const VIEWPORT_3D_STATS_DEFAULT_Z: u16 = VIEWPORT_3D_DEFAULT_Z + 10;

/// Sub-node offset for the stats overlay expand/collapse toggle badge.
///
/// Disjoint from [`crate::GizmoAxis`] (`1..=6`) and [`crate::Viewport3DToolbarAction`] (`100..=107`).
pub const VIEWPORT_3D_STATS_TOGGLE_SUB_OFFSET: u64 = 201;

/// Sub-node offset for the expanded stats card backdrop hit region.
pub const VIEWPORT_3D_STATS_BG_SUB_OFFSET: u64 = 200;

const CARD_RADIUS: f32 = 8.0;
const BADGE_RADIUS: f32 = 8.0;
const CARD_WIDTH: f32 = 176.0;
const BASE_ROW_COUNT: usize = 5;
const CARD_HEADER_AND_PADDING: f32 = 33.0;
const BADGE_WIDTH: f32 = 68.0;
const BADGE_HEIGHT: f32 = 24.0;
const CARD_PADDING: f32 = 8.0;
const ROW_HEIGHT: f32 = 15.0;

/// Mesh and render telemetry displayed by [`Viewport3DStatsOverlayDesc`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Viewport3DStatsData {
    /// Total mesh vertex count.
    pub vertex_count: u32,
    /// Total mesh triangle count.
    pub triangle_count: u32,
    /// Axis-aligned bounding box extents `[width, height, depth]` in world units.
    pub bounds_size: [f32; 3],
    /// Current dynamic render resolution scale factor (e.g. `1.0`, `0.5`).
    pub render_scale: f32,
    /// Active camera projection mode.
    pub projection: ProjectionMode,
}

impl Default for Viewport3DStatsData {
    fn default() -> Self {
        Self {
            vertex_count: 0,
            triangle_count: 0,
            bounds_size: [0.0, 0.0, 0.0],
            render_scale: 1.0,
            projection: ProjectionMode::Perspective,
        }
    }
}

impl Viewport3DStatsData {
    /// Creates zeroed statistics data with `1.0` render scale and `Perspective` projection.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            vertex_count: 0,
            triangle_count: 0,
            bounds_size: [0.0, 0.0, 0.0],
            render_scale: 1.0,
            projection: ProjectionMode::Perspective,
        }
    }

    /// Sets vertex and triangle counts.
    #[must_use]
    pub const fn with_counts(mut self, vertex_count: u32, triangle_count: u32) -> Self {
        self.vertex_count = vertex_count;
        self.triangle_count = triangle_count;
        self
    }

    /// Sets the bounding-box `[width, height, depth]` dimensions.
    #[must_use]
    pub const fn with_bounds_size(mut self, bounds_size: [f32; 3]) -> Self {
        self.bounds_size = bounds_size;
        self
    }

    /// Sets the displayed render scale multiplier.
    #[must_use]
    pub const fn with_render_scale(mut self, render_scale: f32) -> Self {
        self.render_scale = render_scale;
        self
    }

    /// Sets the displayed camera projection mode.
    #[must_use]
    pub const fn with_projection(mut self, projection: ProjectionMode) -> Self {
        self.projection = projection;
        self
    }
}

/// Customizable display labels for [`Viewport3DStatsOverlayDesc`] (English defaults).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Viewport3DStatsOverlayLabels<'a> {
    /// Compact badge label when collapsed (and header title when expanded).
    pub badge: &'a str,
    /// Vertices row prefix.
    pub vertices: &'a str,
    /// Triangles row prefix.
    pub triangles: &'a str,
    /// Bounds row prefix.
    pub bounds: &'a str,
    /// Render scale row prefix.
    pub scale: &'a str,
    /// Projection row prefix.
    pub projection: &'a str,
    /// Perspective mode display value.
    pub perspective: &'a str,
    /// Orthographic mode display value.
    pub orthographic: &'a str,
}

impl Default for Viewport3DStatsOverlayLabels<'static> {
    fn default() -> Self {
        Self {
            badge: "Stats",
            vertices: "Verts",
            triangles: "Tris",
            bounds: "Bounds",
            scale: "Scale",
            projection: "Proj",
            perspective: "Persp",
            orthographic: "Ortho",
        }
    }
}

/// Descriptor for the [`Viewport3DStatsOverlay`] corner HUD widget.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Viewport3DStatsOverlayDesc<'a> {
    /// Telemetry snapshot to display.
    pub stats: Viewport3DStatsData,
    /// Host viewport width below which the card auto-collapses into a compact badge (default `420.0`).
    pub collapse_width: f32,
    /// Explicit user expand/collapse override (`None` = auto-collapse by `collapse_width`).
    pub expanded_override: Option<bool>,
    /// Anchor corner or edge inside the host viewport (default `BottomLeft`).
    pub anchor: Viewport3DHudAnchor,
    /// Inset margin from host viewport edges in logical pixels (default `12.0`).
    pub margin: f32,
    /// Base draw-order key (default `VIEWPORT_3D_DEFAULT_Z + 10`).
    pub z: u16,
    /// Whether the expand/collapse toggle badge is hovered.
    pub hovered_toggle: bool,
    /// Whether interactive hit regions are emitted.
    pub interactive: bool,
    /// Customizable English/localized labels.
    pub labels: Viewport3DStatsOverlayLabels<'a>,
    /// Optional extra `(label, value)` telemetry rows appended below the 5 built-in rows.
    pub extra_rows: &'a [(&'a str, &'a str)],
    /// Accessibility label for the stats overlay.
    pub alt: &'a str,
}

impl Default for Viewport3DStatsOverlayDesc<'static> {
    fn default() -> Self {
        Self::new(Viewport3DStatsData::default())
    }
}

impl<'a> Viewport3DStatsOverlayDesc<'a> {
    /// Creates a stats overlay descriptor with default thresholds and English labels.
    #[must_use]
    pub fn new(stats: Viewport3DStatsData) -> Self {
        Self {
            stats,
            collapse_width: VIEWPORT_3D_STATS_DEFAULT_COLLAPSE_WIDTH,
            expanded_override: None,
            anchor: Viewport3DHudAnchor::BottomLeft,
            margin: VIEWPORT_3D_STATS_DEFAULT_MARGIN,
            z: VIEWPORT_3D_STATS_DEFAULT_Z,
            hovered_toggle: false,
            interactive: true,
            labels: Viewport3DStatsOverlayLabels::default(),
            extra_rows: &[],
            alt: "3D Viewport Statistics",
        }
    }

    /// Sets the auto-collapse width threshold in logical pixels.
    #[must_use]
    pub fn with_collapse_width(mut self, width: f32) -> Self {
        self.collapse_width = if width.is_finite() && width > 0.0 {
            width
        } else {
            VIEWPORT_3D_STATS_DEFAULT_COLLAPSE_WIDTH
        };
        self
    }

    /// Sets an explicit expand/collapse override (`None` restores automatic width-based behavior).
    #[must_use]
    pub const fn with_expanded_override(mut self, expanded: Option<bool>) -> Self {
        self.expanded_override = expanded;
        self
    }

    /// Sets the anchor corner or edge inside the host viewport.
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
            VIEWPORT_3D_STATS_DEFAULT_MARGIN
        };
        self
    }

    /// Sets the base draw-order key.
    #[must_use]
    pub const fn with_z(mut self, z: u16) -> Self {
        self.z = z;
        self
    }

    /// Sets hover feedback state for the expand/collapse toggle badge.
    #[must_use]
    pub const fn with_hovered_toggle(mut self, hovered: bool) -> Self {
        self.hovered_toggle = hovered;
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
    pub const fn with_labels(mut self, labels: Viewport3DStatsOverlayLabels<'a>) -> Self {
        self.labels = labels;
        self
    }

    /// Appends extra `(label, value)` telemetry rows below the 5 built-in rows.
    #[must_use]
    pub const fn with_extra_rows(mut self, extra_rows: &'a [(&'a str, &'a str)]) -> Self {
        self.extra_rows = extra_rows;
        self
    }

    /// Computes the expanded card height for `5 + extra_rows.len()` rows.
    #[must_use]
    pub fn card_height(&self) -> f32 {
        CARD_HEADER_AND_PADDING + (BASE_ROW_COUNT + self.extra_rows.len()) as f32 * ROW_HEIGHT
    }

    /// Sets the accessibility label.
    #[must_use]
    pub const fn with_alt(mut self, alt: &'a str) -> Self {
        self.alt = alt;
        self
    }

    /// Returns whether the overlay should render expanded for `host_rect`.
    #[must_use]
    pub fn is_expanded(&self, host_rect: Rect) -> bool {
        self.expanded_override
            .unwrap_or_else(|| host_rect.width() >= self.collapse_width)
    }

    /// Deterministic sub-hit node id for the expand/collapse toggle under `base`.
    #[must_use]
    pub const fn toggle_hit_node(base: u64) -> u64 {
        base.wrapping_add(VIEWPORT_3D_STATS_TOGGLE_SUB_OFFSET)
    }

    /// Returns `true` if `hit_node` matches the stats toggle sub-hit for `base`.
    #[must_use]
    pub const fn is_toggle_hit_node(base: u64, hit_node: u64) -> bool {
        hit_node == Self::toggle_hit_node(base)
    }

    /// 按已知展开态推导叠层外框矩形，避免单帧重复判定展开态。
    #[must_use]
    pub fn overlay_rect_for_expanded(&self, host_rect: Rect, expanded: bool) -> Rect {
        let margin = if self.margin.is_finite() && self.margin >= 0.0 {
            normalize_zero(self.margin)
        } else {
            VIEWPORT_3D_STATS_DEFAULT_MARGIN
        };
        let safe_host_w = if host_rect.width().is_finite() && host_rect.width() > 0.0 {
            host_rect.width()
        } else {
            0.0
        };
        let size = if expanded {
            Vec2::new(
                CARD_WIDTH.min((safe_host_w - margin * 2.0).max(BADGE_WIDTH)),
                self.card_height(),
            )
        } else {
            Vec2::new(BADGE_WIDTH, BADGE_HEIGHT)
        };
        anchor_hud_rect(host_rect, size, self.anchor, margin)
    }

    /// 按已知外框矩形与展开态推导折叠按钮矩形。
    #[must_use]
    pub fn toggle_rect_for_layout(outer: Rect, expanded: bool) -> Rect {
        let ox = if outer.origin.x.is_finite() {
            normalize_zero(outer.origin.x)
        } else {
            0.0
        };
        let oy = if outer.origin.y.is_finite() {
            normalize_zero(outer.origin.y)
        } else {
            0.0
        };
        let ow = if outer.width().is_finite() && outer.width() > 0.0 {
            normalize_zero(outer.width())
        } else {
            0.0
        };
        let oh = if outer.height().is_finite() && outer.height() > 0.0 {
            normalize_zero(outer.height())
        } else {
            0.0
        };
        if expanded {
            let pad_x = CARD_PADDING.min(ow * 0.5);
            let top_pad = 5.0_f32.min(oh);
            let toggle_w = (ow - pad_x * 2.0).max(0.0);
            let toggle_h = 18.0_f32.min((oh - top_pad).max(0.0));
            Rect::new(
                normalize_zero(ox + pad_x),
                normalize_zero(oy + top_pad),
                normalize_zero(toggle_w),
                normalize_zero(toggle_h),
            )
        } else {
            Rect::new(ox, oy, ow, oh)
        }
    }

    /// Computes the outer bounding rectangle of the overlay (card or compact badge) inside `host_rect`.
    #[must_use]
    pub fn overlay_rect(&self, host_rect: Rect) -> Rect {
        let expanded = self.is_expanded(host_rect);
        self.overlay_rect_for_expanded(host_rect, expanded)
    }

    /// Computes the clickable toggle badge rectangle inside `host_rect`.
    #[must_use]
    pub fn toggle_rect(&self, host_rect: Rect) -> Rect {
        let expanded = self.is_expanded(host_rect);
        let outer = self.overlay_rect_for_expanded(host_rect, expanded);
        Self::toggle_rect_for_layout(outer, expanded)
    }

    /// Formats the 5 telemetry lines displayed in expanded mode.
    #[must_use]
    pub fn formatted_lines(&self) -> [String; 5] {
        let bx = if self.stats.bounds_size[0].is_finite() {
            normalize_zero(self.stats.bounds_size[0].max(0.0))
        } else {
            0.0
        };
        let by = if self.stats.bounds_size[1].is_finite() {
            normalize_zero(self.stats.bounds_size[1].max(0.0))
        } else {
            0.0
        };
        let bz = if self.stats.bounds_size[2].is_finite() {
            normalize_zero(self.stats.bounds_size[2].max(0.0))
        } else {
            0.0
        };
        let scale = if self.stats.render_scale.is_finite() {
            normalize_zero(self.stats.render_scale.max(0.0))
        } else {
            1.0
        };
        let proj = match self.stats.projection {
            ProjectionMode::Perspective => self.labels.perspective,
            ProjectionMode::Orthographic => self.labels.orthographic,
        };
        [
            format!("{}: {}", self.labels.vertices, self.stats.vertex_count),
            format!("{}: {}", self.labels.triangles, self.stats.triangle_count),
            format!("{}: {bx:.1}x{by:.1}x{bz:.1}", self.labels.bounds),
            format!("{}: {scale:.2}x", self.labels.scale),
            format!("{}: {proj}", self.labels.projection),
        ]
    }

    /// Formats the 5 built-in telemetry lines followed by any [`Self::extra_rows`].
    #[must_use]
    pub fn all_formatted_lines(&self) -> Vec<String> {
        let base = self.formatted_lines();
        let mut lines = Vec::with_capacity(base.len() + self.extra_rows.len());
        lines.extend(base);
        for &(label, value) in self.extra_rows {
            lines.push(format!("{label}: {value}"));
        }
        lines
    }
}

/// Emits primitives and hit regions for [`Viewport3DStatsOverlayDesc`] without text glyph shaping.
#[must_use]
pub fn emit_viewport_3d_stats_overlay(
    node: u64,
    host_rect: Rect,
    desc: &Viewport3DStatsOverlayDesc<'_>,
    state: ControlState,
) -> WidgetOutput {
    emit_viewport_3d_stats_overlay_with_shaper(node, host_rect, desc, state, |_, _, _| Vec::new())
}

/// Emits primitives and hit regions for [`Viewport3DStatsOverlayDesc`] with a custom text shaper.
#[must_use]
pub fn emit_viewport_3d_stats_overlay_with_shaper<F>(
    node: u64,
    host_rect: Rect,
    desc: &Viewport3DStatsOverlayDesc<'_>,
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
    let expanded = desc.is_expanded(host_rect);
    let outer_rect = desc.overlay_rect_for_expanded(host_rect, expanded);
    if !outer_rect.width().is_finite()
        || !outer_rect.height().is_finite()
        || outer_rect.width() <= 4.0
        || outer_rect.height() <= 4.0
    {
        return WidgetOutput::default();
    }
    let toggle_rect = Viewport3DStatsOverlayDesc::toggle_rect_for_layout(outer_rect, expanded);
    let base_z = desc.z;
    let ctrl_z = base_z.saturating_add(1);
    let text_z = base_z.saturating_add(2);
    let active_interactive = desc.interactive && !state.disabled;

    let mut primitives = Vec::with_capacity(8);
    let mut payloads: Vec<GpuPayload> = Vec::new();
    let mut sub_hits = Vec::with_capacity(2);

    let outer_radius = if expanded { CARD_RADIUS } else { BADGE_RADIUS };
    let mut chrome = SurfaceChrome::overlay(outer_rect, base_z)
        .with_node(node)
        .with_radius(outer_radius)
        .with_elevation(OverlayElevationTier::Island)
        .with_border_width(1.0)
        .with_opacity(opacity);
    if !expanded && desc.hovered_toggle {
        chrome = chrome.with_border_token(Token::OUTLINE_STRONG);
    }

    if expanded {
        if desc.hovered_toggle {
            let mut header_btn = instance(
                toggle_rect,
                [4.0; 4],
                Token::HOVER,
                Token::NONE,
                0.0,
                0.0,
                PrimType::RoundedRect,
                SubElement::Background,
                ctrl_z,
            );
            header_btn.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(ctrl_z, opacity);
            primitives.push(header_btn);
        }

        // 复用单一临时字符串缓冲完成标题与全部遥测行格式化，消除每帧 Vec<String> 及多行堆分配。
        let mut text_buf = String::with_capacity(48);
        let _ = write!(&mut text_buf, "{} -", desc.labels.badge);
        let header_quads = shape(
            &text_buf,
            Vec2::new(toggle_rect.origin.x + 6.0, toggle_rect.origin.y + 2.0),
            11.0,
        );
        glyphs_with_opacity(
            &header_quads,
            Token::TEXT_PRIMARY,
            opacity,
            text_z,
            &mut primitives,
            &mut payloads,
        );

        let bx = if desc.stats.bounds_size[0].is_finite() {
            normalize_zero(desc.stats.bounds_size[0].max(0.0))
        } else {
            0.0
        };
        let by = if desc.stats.bounds_size[1].is_finite() {
            normalize_zero(desc.stats.bounds_size[1].max(0.0))
        } else {
            0.0
        };
        let bz = if desc.stats.bounds_size[2].is_finite() {
            normalize_zero(desc.stats.bounds_size[2].max(0.0))
        } else {
            0.0
        };
        let scale = if desc.stats.render_scale.is_finite() {
            normalize_zero(desc.stats.render_scale.max(0.0))
        } else {
            1.0
        };
        let proj = match desc.stats.projection {
            ProjectionMode::Perspective => desc.labels.perspective,
            ProjectionMode::Orthographic => desc.labels.orthographic,
        };

        let mut emit_row = |idx: usize, line: &str| {
            let y = outer_rect.origin.y + 26.0 + idx as f32 * ROW_HEIGHT;
            let quads = shape(line, Vec2::new(outer_rect.origin.x + CARD_PADDING, y), 10.5);
            glyphs_with_opacity(
                &quads,
                Token::TEXT_SECONDARY,
                opacity,
                text_z,
                &mut primitives,
                &mut payloads,
            );
        };

        text_buf.clear();
        let _ = write!(
            &mut text_buf,
            "{}: {}",
            desc.labels.vertices, desc.stats.vertex_count
        );
        emit_row(0, &text_buf);

        text_buf.clear();
        let _ = write!(
            &mut text_buf,
            "{}: {}",
            desc.labels.triangles, desc.stats.triangle_count
        );
        emit_row(1, &text_buf);

        text_buf.clear();
        let _ = write!(
            &mut text_buf,
            "{}: {bx:.1}x{by:.1}x{bz:.1}",
            desc.labels.bounds
        );
        emit_row(2, &text_buf);

        text_buf.clear();
        let _ = write!(&mut text_buf, "{}: {scale:.2}x", desc.labels.scale);
        emit_row(3, &text_buf);

        text_buf.clear();
        let _ = write!(&mut text_buf, "{}: {proj}", desc.labels.projection);
        emit_row(4, &text_buf);

        for (extra_idx, &(label, value)) in desc.extra_rows.iter().enumerate() {
            text_buf.clear();
            let _ = write!(&mut text_buf, "{label}: {value}");
            emit_row(BASE_ROW_COUNT + extra_idx, &text_buf);
        }

        if active_interactive {
            sub_hits.push(
                HitRegion::new(
                    node.wrapping_add(VIEWPORT_3D_STATS_BG_SUB_OFFSET),
                    CONTROL_LAYER,
                    u32::from(base_z),
                    outer_rect,
                )
                .with_shape(Shape::Rounded {
                    radii: [CARD_RADIUS; 4],
                    corner_n: 2.0,
                })
                .with_cursor(CursorKind::Default),
            );
            sub_hits.push(
                HitRegion::new(
                    Viewport3DStatsOverlayDesc::toggle_hit_node(node),
                    CONTROL_LAYER,
                    u32::from(ctrl_z),
                    toggle_rect,
                )
                .with_shape(Shape::Rounded {
                    radii: [4.0; 4],
                    corner_n: 2.0,
                })
                .with_cursor(CursorKind::Pointer),
            );
        }
    } else {
        if desc.hovered_toggle {
            let mut hover_wash = instance(
                outer_rect,
                [BADGE_RADIUS; 4],
                Token::HOVER,
                Token::NONE,
                0.0,
                0.0,
                PrimType::RoundedRect,
                SubElement::Background,
                ctrl_z,
            );
            hover_wash.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(ctrl_z, opacity);
            primitives.push(hover_wash);
        }

        let badge_text = format!("{} +", desc.labels.badge);
        let badge_quads = shape(
            &badge_text,
            Vec2::new(outer_rect.origin.x + 8.0, outer_rect.origin.y + 5.0),
            11.0,
        );
        glyphs_with_opacity(
            &badge_quads,
            Token::TEXT_PRIMARY,
            opacity,
            text_z,
            &mut primitives,
            &mut payloads,
        );

        if active_interactive {
            sub_hits.push(
                HitRegion::new(
                    Viewport3DStatsOverlayDesc::toggle_hit_node(node),
                    CONTROL_LAYER,
                    u32::from(ctrl_z),
                    toggle_rect,
                )
                .with_shape(Shape::Rounded {
                    radii: [BADGE_RADIUS; 4],
                    corner_n: 2.0,
                })
                .with_cursor(CursorKind::Pointer),
            );
        }
    }

    let mut a11y =
        A11yNode::new(Role::Status, desc.alt.to_owned(), outer_rect).disabled(state.disabled);
    if active_interactive {
        a11y = a11y.clickable();
    }

    WidgetOutput {
        primitives,
        payloads,
        hit: active_interactive.then(|| {
            HitRegion::new(node, CONTROL_LAYER, u32::from(base_z), outer_rect)
                .with_shape(Shape::Rounded {
                    radii: [if expanded { CARD_RADIUS } else { BADGE_RADIUS }; 4],
                    corner_n: 2.0,
                })
                .with_cursor(CursorKind::Pointer)
        }),
        sub_hits: sub_hits.into(),
        a11y: Some(a11y),
        focusable: false,
        ..Default::default()
    }
    .with_surface(chrome)
}
