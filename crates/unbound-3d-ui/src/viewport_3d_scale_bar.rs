//! World-space scale bar HUD widget (`Viewport3DScaleBar`).
//!
//! Computes clean `1-2-5` stepped world-space lengths (`10^k * {1, 2, 5}`) from the
//! active [`OrbitCamera`] distance, vertical FOV, and viewport height in both
//! `Perspective` and `Orthographic` projections, and renders a crisp bracket scale bar
//! with formatted unit label.

use accesskit::Role;
use unbound_3d_core::OrbitCamera;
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

/// Default target bar width in logical pixels.
pub const VIEWPORT_3D_SCALE_BAR_DEFAULT_WIDTH_PX: f32 = 96.0;

/// Default inset margin from the host viewport edges in logical pixels.
pub const VIEWPORT_3D_SCALE_BAR_DEFAULT_MARGIN: f32 = 12.0;

/// Default draw-order key for the scale bar (above the 3D surface).
pub const VIEWPORT_3D_SCALE_BAR_DEFAULT_Z: u16 = VIEWPORT_3D_DEFAULT_Z + 10;

/// Sub-node offset for the scale bar hit region.
pub const VIEWPORT_3D_SCALE_BAR_BG_SUB_OFFSET: u64 = 300;

const PILL_RADIUS: f32 = 8.0;
const PILL_HEIGHT: f32 = 30.0;
const PILL_PAD_X: f32 = 10.0;
const BAR_STROKE: f32 = 2.0;
const TICK_HEIGHT: f32 = 6.0;

/// Calculated world-space and screen-space metrics for [`Viewport3DScaleBarDesc`].
#[derive(Debug, Clone, PartialEq)]
pub struct Viewport3DScaleBarMetrics {
    /// Snapped `1-2-5` world-space length represented by the bar.
    pub world_length: f32,
    /// Exact screen-space bar width in logical pixels corresponding to `world_length`.
    pub pixel_width: f32,
    /// Human-readable formatted label (e.g. `"2 m"`, `"0.5 m"`, `"10"`).
    pub label: String,
}

/// Computes `1-2-5` stepped world-space scale bar metrics using `"m"` as the default unit label.
#[must_use]
pub fn compute_world_scale_bar(
    camera: &OrbitCamera,
    viewport_height_px: f32,
    target_bar_width_px: f32,
) -> Viewport3DScaleBarMetrics {
    compute_world_scale_bar_with_unit(camera, viewport_height_px, target_bar_width_px, "m")
}

/// Computes `1-2-5` stepped world-space scale bar metrics with an explicit unit suffix.
///
/// Works consistently for both `ProjectionMode::Perspective` (at target plane depth `camera.distance`)
/// and `ProjectionMode::Orthographic` (where `half_h = camera.distance * tan(fov_y / 2)`).
#[must_use]
pub fn compute_world_scale_bar_with_unit(
    camera: &OrbitCamera,
    viewport_height_px: f32,
    target_bar_width_px: f32,
    unit_label: &str,
) -> Viewport3DScaleBarMetrics {
    let distance = if camera.distance.is_finite() {
        f64::from(camera.distance).abs().clamp(1e-6, 1.0e30)
    } else {
        1.0
    };
    let fov_y = if camera.fov_y_rad.is_finite() {
        f64::from(camera.fov_y_rad).clamp(0.01, core::f64::consts::PI - 0.01)
    } else {
        45.0_f64.to_radians()
    };
    let vp_h = if viewport_height_px.is_finite() && viewport_height_px > 1.0 {
        f64::from(viewport_height_px).clamp(1.0, 1.0e6)
    } else {
        1.0
    };
    let target_px = if target_bar_width_px.is_finite() && target_bar_width_px >= 8.0 {
        f64::from(target_bar_width_px).clamp(8.0, 16_384.0)
    } else {
        f64::from(VIEWPORT_3D_SCALE_BAR_DEFAULT_WIDTH_PX)
    };

    let world_height = 2.0 * distance * (fov_y * 0.5).tan();
    let world_per_px = (world_height / vp_h).max(1e-12);
    let raw_world = (world_per_px * target_px).max(1e-12);

    let exp = raw_world.log10().floor();
    let pow10 = 10.0_f64.powf(exp);
    let mantissa = raw_world / pow10;
    let step = if !mantissa.is_finite() || mantissa < 1.5 {
        1.0
    } else if mantissa < 3.5 {
        2.0
    } else if mantissa < 7.5 {
        5.0
    } else {
        10.0
    };
    let world_length_f64 = (step * pow10).clamp(1e-12, 1.0e30);
    let pixel_width_f64 = (world_length_f64 / world_per_px).clamp(8.0, 16_384.0);
    let world_length = if world_length_f64.is_finite() {
        normalize_zero(world_length_f64 as f32)
    } else {
        1.0
    };
    let pixel_width = if pixel_width_f64.is_finite() {
        normalize_zero(pixel_width_f64 as f32)
    } else {
        VIEWPORT_3D_SCALE_BAR_DEFAULT_WIDTH_PX
    };
    let label = format_scale_label(world_length, unit_label);

    Viewport3DScaleBarMetrics {
        world_length,
        pixel_width,
        label,
    }
}

fn format_scale_label(world_length: f32, unit_label: &str) -> String {
    let safe_len = if world_length.is_finite() && world_length > 0.0 {
        normalize_zero(world_length)
    } else {
        1.0
    };
    let num = if safe_len >= 10000.0 || safe_len < 0.001 {
        format!("{safe_len:.2e}")
    } else if safe_len >= 1.0 {
        let rounded = normalize_zero(safe_len.round());
        if (safe_len - rounded).abs() < 1e-4 {
            format!("{rounded:.0}")
        } else {
            let s = format!("{safe_len:.2}");
            s.trim_end_matches('0').trim_end_matches('.').to_owned()
        }
    } else {
        let s = format!("{safe_len:.4}");
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    };
    let unit = unit_label.trim();
    if unit.is_empty() {
        num
    } else {
        format!("{num} {unit}")
    }
}

/// Descriptor for the [`Viewport3DScaleBar`] world-space scale bar HUD widget.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Viewport3DScaleBarDesc<'a> {
    /// Active 3D camera used to compute world-to-pixel scale.
    pub camera: OrbitCamera,
    /// Target bar width in logical pixels before 1-2-5 snapping (default `96.0`).
    pub target_width_px: f32,
    /// Unit suffix appended to the formatted world length (default `"m"`).
    pub unit_label: &'a str,
    /// Anchor corner or edge inside the host viewport (default `BottomRight`).
    pub anchor: Viewport3DHudAnchor,
    /// Inset margin from host viewport edges in logical pixels (default `12.0`).
    pub margin: f32,
    /// Base draw-order key (default `VIEWPORT_3D_DEFAULT_Z + 10`).
    pub z: u16,
    /// Whether the scale bar emits a blocking hit region (default `true`).
    pub interactive: bool,
    /// Accessibility label for the scale bar.
    pub alt: &'a str,
}

impl Default for Viewport3DScaleBarDesc<'static> {
    fn default() -> Self {
        Self::new(OrbitCamera::default())
    }
}

impl<'a> Viewport3DScaleBarDesc<'a> {
    /// Creates a scale bar descriptor synchronized with `camera`.
    #[must_use]
    pub fn new(camera: OrbitCamera) -> Self {
        Self {
            camera,
            target_width_px: VIEWPORT_3D_SCALE_BAR_DEFAULT_WIDTH_PX,
            unit_label: "m",
            anchor: Viewport3DHudAnchor::BottomRight,
            margin: VIEWPORT_3D_SCALE_BAR_DEFAULT_MARGIN,
            z: VIEWPORT_3D_SCALE_BAR_DEFAULT_Z,
            interactive: true,
            alt: "3D Viewport Scale Bar",
        }
    }

    /// Sets the target bar width in logical pixels.
    #[must_use]
    pub fn with_target_width_px(mut self, width_px: f32) -> Self {
        self.target_width_px = if width_px.is_finite() && width_px >= 8.0 {
            width_px
        } else {
            VIEWPORT_3D_SCALE_BAR_DEFAULT_WIDTH_PX
        };
        self
    }

    /// Sets the unit label suffix (e.g. `"m"`, `"cm"`, `"mm"`, or `""`).
    #[must_use]
    pub const fn with_unit_label(mut self, unit_label: &'a str) -> Self {
        self.unit_label = unit_label;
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
            VIEWPORT_3D_SCALE_BAR_DEFAULT_MARGIN
        };
        self
    }

    /// Sets the base draw-order key.
    #[must_use]
    pub const fn with_z(mut self, z: u16) -> Self {
        self.z = z;
        self
    }

    /// Enables or disables the pointer-blocking hit region.
    #[must_use]
    pub const fn with_interactive(mut self, interactive: bool) -> Self {
        self.interactive = interactive;
        self
    }

    /// Sets the accessibility label.
    #[must_use]
    pub const fn with_alt(mut self, alt: &'a str) -> Self {
        self.alt = alt;
        self
    }

    /// Computes the scale bar metrics for `host_rect`.
    #[must_use]
    pub fn metrics(&self, host_rect: Rect) -> Viewport3DScaleBarMetrics {
        compute_world_scale_bar_with_unit(
            &self.camera,
            host_rect.height(),
            self.target_width_px,
            self.unit_label,
        )
    }

    /// 复用已计算的比例尺度量结果推导外层胶囊矩形，避免单帧内重复计算与文本分配。
    #[must_use]
    pub fn scale_bar_rect_for_metrics(
        &self,
        host_rect: Rect,
        metrics: &Viewport3DScaleBarMetrics,
    ) -> Rect {
        let margin = if self.margin.is_finite() && self.margin >= 0.0 {
            normalize_zero(self.margin)
        } else {
            VIEWPORT_3D_SCALE_BAR_DEFAULT_MARGIN
        };
        let safe_host_w = if host_rect.width().is_finite() && host_rect.width() > 0.0 {
            host_rect.width()
        } else {
            0.0
        };
        let safe_px_w = if metrics.pixel_width.is_finite() && metrics.pixel_width >= 8.0 {
            metrics.pixel_width.min(16_384.0)
        } else {
            VIEWPORT_3D_SCALE_BAR_DEFAULT_WIDTH_PX
        };
        let max_w = (safe_host_w - margin * 2.0).max(32.0);
        let pill_w = (safe_px_w + PILL_PAD_X * 2.0).min(max_w);
        anchor_hud_rect(
            host_rect,
            Vec2::new(pill_w, PILL_HEIGHT),
            self.anchor,
            margin,
        )
    }

    /// Computes the outer container rectangle inside `host_rect`.
    #[must_use]
    pub fn scale_bar_rect(&self, host_rect: Rect) -> Rect {
        let metrics = self.metrics(host_rect);
        self.scale_bar_rect_for_metrics(host_rect, &metrics)
    }
}

/// Emits primitives and hit regions for [`Viewport3DScaleBarDesc`] without text glyph shaping.
#[must_use]
pub fn emit_viewport_3d_scale_bar(
    node: u64,
    host_rect: Rect,
    desc: &Viewport3DScaleBarDesc<'_>,
    state: ControlState,
) -> WidgetOutput {
    emit_viewport_3d_scale_bar_with_shaper(node, host_rect, desc, state, |_, _, _| Vec::new())
}

/// Emits primitives and hit regions for [`Viewport3DScaleBarDesc`] with a custom text shaper.
#[must_use]
pub fn emit_viewport_3d_scale_bar_with_shaper<F>(
    node: u64,
    host_rect: Rect,
    desc: &Viewport3DScaleBarDesc<'_>,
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
    let metrics = desc.metrics(host_rect);
    let pill_rect = desc.scale_bar_rect_for_metrics(host_rect, &metrics);
    if !pill_rect.width().is_finite()
        || !pill_rect.height().is_finite()
        || pill_rect.width() <= 4.0
        || pill_rect.height() <= 4.0
    {
        return WidgetOutput::default();
    }
    let base_z = desc.z;
    let bar_z = base_z.saturating_add(1);
    let text_z = base_z.saturating_add(2);
    let active_interactive = desc.interactive && !state.disabled;

    let mut primitives = Vec::with_capacity(6);
    let mut payloads: Vec<GpuPayload> = Vec::new();
    let mut sub_hits = Vec::with_capacity(1);

    // 比例尺浮层底板统一经 `SurfaceChrome::overlay` 解析（8dp 圆角与 Island 20dp 海拔阴影）。
    let chrome = SurfaceChrome::overlay(pill_rect, base_z)
        .with_node(node)
        .with_radius(PILL_RADIUS)
        .with_elevation(OverlayElevationTier::Island)
        .with_border_width(1.0)
        .with_opacity(opacity);

    let bar_w = metrics
        .pixel_width
        .min((pill_rect.width() - PILL_PAD_X * 2.0).max(8.0));
    let bar_x = pill_rect.origin.x + (pill_rect.width() - bar_w) * 0.5;
    let bar_y = pill_rect.max().y - 7.0;

    // Horizontal scale line.
    let mut h_bar = instance(
        Rect::new(bar_x, bar_y, bar_w, BAR_STROKE),
        [0.0; 4],
        Token::TEXT_PRIMARY,
        Token::NONE,
        0.0,
        0.0,
        PrimType::RoundedRect,
        SubElement::Content,
        bar_z,
    );
    h_bar.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(bar_z, opacity);
    primitives.push(h_bar);

    // Left end tick.
    let mut left_tick = instance(
        Rect::new(
            bar_x,
            bar_y - TICK_HEIGHT + BAR_STROKE,
            BAR_STROKE,
            TICK_HEIGHT,
        ),
        [0.0; 4],
        Token::TEXT_PRIMARY,
        Token::NONE,
        0.0,
        0.0,
        PrimType::RoundedRect,
        SubElement::Content,
        bar_z,
    );
    left_tick.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(bar_z, opacity);
    primitives.push(left_tick);

    // Right end tick.
    let mut right_tick = instance(
        Rect::new(
            bar_x + bar_w - BAR_STROKE,
            bar_y - TICK_HEIGHT + BAR_STROKE,
            BAR_STROKE,
            TICK_HEIGHT,
        ),
        [0.0; 4],
        Token::TEXT_PRIMARY,
        Token::NONE,
        0.0,
        0.0,
        PrimType::RoundedRect,
        SubElement::Content,
        bar_z,
    );
    right_tick.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(bar_z, opacity);
    primitives.push(right_tick);

    // Label above the bracket.
    let font_size = 10.5;
    let est_w =
        (metrics.label.chars().count() as f32 * 5.8).min((pill_rect.width() - 8.0).max(0.0));
    let label_origin = Vec2::new(
        pill_rect.origin.x + ((pill_rect.width() - est_w) * 0.5).max(4.0),
        pill_rect.origin.y + 4.0,
    );
    let quads = shape(&metrics.label, label_origin, font_size);
    glyphs_with_opacity(
        &quads,
        Token::TEXT_PRIMARY,
        opacity,
        text_z,
        &mut primitives,
        &mut payloads,
    );

    if active_interactive {
        sub_hits.push(
            HitRegion::new(
                node.wrapping_add(VIEWPORT_3D_SCALE_BAR_BG_SUB_OFFSET),
                CONTROL_LAYER,
                u32::from(base_z),
                pill_rect,
            )
            .with_shape(Shape::Rounded {
                radii: [PILL_RADIUS; 4],
                corner_n: 2.0,
            })
            .with_cursor(CursorKind::Default),
        );
    }

    let a11y = A11yNode::new(Role::Status, desc.alt.to_owned(), pill_rect).disabled(state.disabled);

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
