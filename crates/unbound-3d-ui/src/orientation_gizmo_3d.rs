//! 3D 方向轴交互指示器（OrientationGizmo3D）。
//!
//! 在 3D 视口角落渲染随相机旋转实时同步的 XYZ 三维坐标轴指示器，
//! 并为 6 个轴端（`+X / -X / +Y / -Y / +Z / -Z`）注册独立命中热区，
//! 支持点击轴端快速切换至对应的六向 [`ViewPreset`] 视角。

use accesskit::Role;
use unbound_3d_core::{OrbitCamera, UpAxis, ViewPreset};
use unbound_a11y::A11yNode;
use unbound_gpu::data::{GpuPrimitiveInstance, PrimType, SubElement};
use unbound_input::{CursorKind, HitRegion, Shape};
use unbound_math::{Rect, Vec2};
use unbound_theme::Token;

use crate::viewport_3d::VIEWPORT_3D_DEFAULT_Z;
use unbound_widgets::CONTROL_LAYER;
use unbound_widgets::primitive::{instance, quad_bezier_stroke};
use unbound_widgets::{
    ControlState, OverlayElevationTier, PointerPhase, SurfaceChrome, WidgetOutput,
};

/// 方向轴指示器默认尺寸（逻辑像素）。
pub const ORIENTATION_GIZMO_DEFAULT_SIZE: f32 = 84.0;

/// 方向轴指示器默认边距（逻辑像素）。
pub const ORIENTATION_GIZMO_DEFAULT_MARGIN: f32 = 12.0;

/// 方向轴指示器默认绘制顺序键（位于 3D 视口内容之上）。
pub const ORIENTATION_GIZMO_DEFAULT_Z: u16 = VIEWPORT_3D_DEFAULT_Z + 10;

#[inline]
fn is_valid_rect(rect: Rect) -> bool {
    rect.origin.x.is_finite()
        && rect.origin.y.is_finite()
        && rect.size.x.is_finite()
        && rect.size.y.is_finite()
        && rect.size.x > 0.0
        && rect.size.y > 0.0
}

#[inline]
fn sanitize_finite_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() { value } else { fallback }
}

#[inline]
fn canonicalize_zero(value: f32) -> f32 {
    if value == 0.0 { 0.0 } else { value }
}

/// 方向轴指示器在 3D 视口内的停靠角落。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GizmoCorner {
    /// 右上角（默认）。
    #[default]
    TopRight,
    /// 左上角。
    TopLeft,
    /// 右下角。
    BottomRight,
    /// 左下角。
    BottomLeft,
}

/// 方向轴指示器的六个可点击轴端。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GizmoAxis {
    /// `+X` 轴端（对应右视图 [`ViewPreset::Right`]）。
    PosX,
    /// `-X` 轴端（对应左视图 [`ViewPreset::Left`]）。
    NegX,
    /// `+Y` 轴端（对应俯视图 [`ViewPreset::Top`]）。
    PosY,
    /// `-Y` 轴端（对应仰视图 [`ViewPreset::Bottom`]）。
    NegY,
    /// `+Z` 轴端（对应正视图 [`ViewPreset::Front`]）。
    PosZ,
    /// `-Z` 轴端（对应背视图 [`ViewPreset::Back`]）。
    NegZ,
}

impl GizmoAxis {
    /// 全部六个轴端常量列表。
    pub const ALL: [Self; 6] = [
        Self::PosX,
        Self::NegX,
        Self::PosY,
        Self::NegY,
        Self::PosZ,
        Self::NegZ,
    ];

    /// Returns the target [`ViewPreset`] when clicking this axis tip in the default Y-up space.
    #[must_use]
    pub const fn view_preset(self) -> ViewPreset {
        self.view_preset_for_axis(UpAxis::YUp)
    }

    /// Returns the target [`ViewPreset`] when clicking this axis tip under the given [`UpAxis`].
    ///
    /// Aligns each axis tip with the camera look-from direction produced by
    /// [`ViewPreset::yaw_pitch_for_axis`] and [`OrbitCamera::basis_vectors`]:
    /// - `YUp`: `+Z` = Front, `-Z` = Back, `+Y` = Top, `-Y` = Bottom, `+X` = Right, `-X` = Left.
    /// - `ZUp`: `-Y` = Front, `+Y` = Back, `+Z` = Top, `-Z` = Bottom, `+X` = Right, `-X` = Left.
    #[must_use]
    pub const fn view_preset_for_axis(self, up_axis: UpAxis) -> ViewPreset {
        match up_axis {
            UpAxis::YUp => match self {
                Self::PosX => ViewPreset::Right,
                Self::NegX => ViewPreset::Left,
                Self::PosY => ViewPreset::Top,
                Self::NegY => ViewPreset::Bottom,
                Self::PosZ => ViewPreset::Front,
                Self::NegZ => ViewPreset::Back,
            },
            UpAxis::ZUp => match self {
                Self::PosX => ViewPreset::Right,
                Self::NegX => ViewPreset::Left,
                Self::PosY => ViewPreset::Back,
                Self::NegY => ViewPreset::Front,
                Self::PosZ => ViewPreset::Top,
                Self::NegZ => ViewPreset::Bottom,
            },
        }
    }

    /// 返回该轴端的世界空间单位方向向量。
    #[must_use]
    pub const fn unit_vector(self) -> [f32; 3] {
        match self {
            Self::PosX => [1.0, 0.0, 0.0],
            Self::NegX => [-1.0, 0.0, 0.0],
            Self::PosY => [0.0, 1.0, 0.0],
            Self::NegY => [0.0, -1.0, 0.0],
            Self::PosZ => [0.0, 0.0, 1.0],
            Self::NegZ => [0.0, 0.0, -1.0],
        }
    }

    /// 返回轴端短标签。
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::PosX => "X",
            Self::NegX => "-X",
            Self::PosY => "Y",
            Self::NegY => "-Y",
            Self::PosZ => "Z",
            Self::NegZ => "-Z",
        }
    }

    /// 是否为正方向轴端。
    #[must_use]
    pub const fn is_positive(self) -> bool {
        matches!(self, Self::PosX | Self::PosY | Self::PosZ)
    }

    /// 深度相同时的确定性绘制与命中优先级（值越大越靠前、越优先命中；正轴优先于负轴，轴序 `X > Y > Z`）。
    #[must_use]
    pub const fn tie_break_priority(self) -> u8 {
        match self {
            Self::NegZ => 0,
            Self::NegY => 1,
            Self::NegX => 2,
            Self::PosZ => 3,
            Self::PosY => 4,
            Self::PosX => 5,
        }
    }

    /// 返回轴线与轴端对应的主题颜色令牌（X=红 / Y=绿 / Z=蓝）。
    #[must_use]
    pub const fn color_token(self) -> Token {
        match self {
            Self::PosX | Self::NegX => Token::ERROR,
            Self::PosY | Self::NegY => Token::SUCCESS,
            Self::PosZ | Self::NegZ => Token::ACCENT,
        }
    }

    /// 返回用于生成子命中热区节点的确定性偏移量（`1..=6`）。
    #[must_use]
    pub const fn sub_id_offset(self) -> u64 {
        match self {
            Self::PosX => 1,
            Self::NegX => 2,
            Self::PosY => 3,
            Self::NegY => 4,
            Self::PosZ => 5,
            Self::NegZ => 6,
        }
    }

    /// 返回给定基础节点标识下的确定性子命中节点标识。
    #[must_use]
    pub const fn hit_node(self, base_node: u64) -> u64 {
        base_node.wrapping_add(self.sub_id_offset())
    }

    /// 根据基础节点标识与命中的子热区节点标识反查对应的 [`GizmoAxis`]。
    #[must_use]
    pub const fn from_hit_node(base_node: u64, hit_node: u64) -> Option<Self> {
        let diff = hit_node.wrapping_sub(base_node);
        match diff {
            1 => Some(Self::PosX),
            2 => Some(Self::NegX),
            3 => Some(Self::PosY),
            4 => Some(Self::NegY),
            5 => Some(Self::PosZ),
            6 => Some(Self::NegZ),
            _ => None,
        }
    }
}

/// 投影到屏幕空间的单个方向轴端数据。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectedGizmoAxis {
    /// 对应方向轴端。
    pub axis: GizmoAxis,
    /// 轴端圆心在屏幕空间的坐标。
    pub screen_pos: Vec2,
    /// 视图空间深度（越大越靠近相机，用于前后遮挡排序）。
    pub depth: f32,
    /// 轴端圆点半径（逻辑像素）。
    pub radius: f32,
}

/// 3D 方向轴交互指示器描述符。
#[derive(Debug, Clone, PartialEq)]
pub struct OrientationGizmo3DDesc<'a> {
    /// 关联的 3D 视口轨道相机。
    pub camera: OrbitCamera,
    /// 指示器在视口内的停靠角落。
    pub corner: GizmoCorner,
    /// 指示器正方形边长（逻辑像素）。
    pub size: f32,
    /// 距离视口边缘的边距（逻辑像素）。
    pub margin: f32,
    /// 当前悬停高亮的轴端（如有）。
    pub hovered_axis: Option<GizmoAxis>,
    /// 是否响应指针点击与悬停交互。
    pub interactive: bool,
    /// 无障碍替代描述文本。
    pub alt: &'a str,
    /// 基础绘制顺序键。
    pub z: u16,
}

impl Default for OrientationGizmo3DDesc<'_> {
    fn default() -> Self {
        Self::new(OrbitCamera::default())
    }
}

impl<'a> OrientationGizmo3DDesc<'a> {
    /// 使用指定相机与默认布局参数创建 [`OrientationGizmo3DDesc`]。
    #[must_use]
    pub fn new(camera: OrbitCamera) -> Self {
        Self {
            camera,
            corner: GizmoCorner::TopRight,
            size: ORIENTATION_GIZMO_DEFAULT_SIZE,
            margin: ORIENTATION_GIZMO_DEFAULT_MARGIN,
            hovered_axis: None,
            interactive: true,
            alt: "3D Orientation Gizmo",
            z: ORIENTATION_GIZMO_DEFAULT_Z,
        }
    }

    /// 设置停靠角落。
    #[must_use]
    pub const fn with_corner(mut self, corner: GizmoCorner) -> Self {
        self.corner = corner;
        self
    }

    /// 设置指示器边长（逻辑像素）。
    #[must_use]
    pub fn with_size(mut self, size: f32) -> Self {
        self.size = if size.is_finite() && size > 0.0 {
            size
        } else {
            ORIENTATION_GIZMO_DEFAULT_SIZE
        };
        self
    }

    /// 设置距离视口边缘的边距（逻辑像素）。
    #[must_use]
    pub fn with_margin(mut self, margin: f32) -> Self {
        self.margin = if margin.is_finite() && margin >= 0.0 {
            margin
        } else {
            ORIENTATION_GIZMO_DEFAULT_MARGIN
        };
        self
    }

    /// 设置当前悬停高亮的轴端。
    #[must_use]
    pub const fn with_hovered_axis(mut self, axis: Option<GizmoAxis>) -> Self {
        self.hovered_axis = axis;
        self
    }

    /// 设置是否开启指针交互。
    #[must_use]
    pub const fn with_interactive(mut self, interactive: bool) -> Self {
        self.interactive = interactive;
        self
    }

    /// 设置无障碍替代描述文本。
    #[must_use]
    pub const fn with_alt(mut self, alt: &'a str) -> Self {
        self.alt = alt;
        self
    }

    /// 设置基础绘制顺序键。
    #[must_use]
    pub const fn with_z(mut self, z: u16) -> Self {
        self.z = z;
        self
    }

    /// 计算指示器在给定 `viewport_rect` 内的布局矩形（对非有限/负尺寸视口执行零 panic 消毒）。
    #[must_use]
    pub fn gizmo_rect(&self, viewport_rect: Rect) -> Rect {
        let size = if self.size.is_finite() && self.size > 0.0 {
            self.size
        } else {
            ORIENTATION_GIZMO_DEFAULT_SIZE
        };
        let margin = if self.margin.is_finite() && self.margin >= 0.0 {
            self.margin
        } else {
            ORIENTATION_GIZMO_DEFAULT_MARGIN
        };
        let ox = sanitize_finite_or(viewport_rect.origin.x, 0.0);
        let oy = sanitize_finite_or(viewport_rect.origin.y, 0.0);
        let vw = if viewport_rect.size.x.is_finite() && viewport_rect.size.x >= 0.0 {
            viewport_rect.size.x
        } else {
            0.0
        };
        let vh = if viewport_rect.size.y.is_finite() && viewport_rect.size.y >= 0.0 {
            viewport_rect.size.y
        } else {
            0.0
        };
        let raw_x = match self.corner {
            GizmoCorner::TopLeft | GizmoCorner::BottomLeft => ox + margin,
            GizmoCorner::TopRight | GizmoCorner::BottomRight => ox + vw - margin - size,
        };
        let raw_y = match self.corner {
            GizmoCorner::TopLeft | GizmoCorner::TopRight => oy + margin,
            GizmoCorner::BottomLeft | GizmoCorner::BottomRight => oy + vh - margin - size,
        };
        Rect::new(
            sanitize_finite_or(raw_x, 0.0),
            sanitize_finite_or(raw_y, 0.0),
            size,
            size,
        )
    }
}

/// 将六个世界方向轴投影到 `gizmo_rect` 屏幕空间，并按深度从后到前排序。
///
/// 对零宽/零高、负尺寸或含 `NaN`/`±Inf` 的 `gizmo_rect` 执行零 panic 确定性消毒。
#[must_use]
pub fn project_gizmo_axes(gizmo_rect: Rect, camera: &OrbitCamera) -> [ProjectedGizmoAxis; 6] {
    let (right, up, forward) = camera.basis_vectors();
    let raw_center = gizmo_rect.center();
    let center =
        if is_valid_rect(gizmo_rect) && raw_center.x.is_finite() && raw_center.y.is_finite() {
            raw_center
        } else {
            Vec2::new(
                sanitize_finite_or(gizmo_rect.origin.x, 0.0),
                sanitize_finite_or(gizmo_rect.origin.y, 0.0),
            )
        };
    let min_dim = if gizmo_rect.size.x.is_finite() && gizmo_rect.size.y.is_finite() {
        gizmo_rect.size.x.min(gizmo_rect.size.y).max(0.0)
    } else {
        0.0
    };
    let arm_len = (min_dim.min(1.0e6) * 0.34).max(8.0);
    let pos_r = (arm_len * 0.24).clamp(5.0, 9.5);
    let neg_r = (arm_len * 0.17).clamp(3.5, 7.0);

    let mut projected = GizmoAxis::ALL.map(|axis| {
        let v = axis.unit_vector();
        let sx = v[0] * right[0] + v[1] * right[1] + v[2] * right[2];
        let sy = v[0] * up[0] + v[1] * up[1] + v[2] * up[2];
        // `forward` 指向相机观察方向；轴端越朝向相机（dot(-forward) 越大），深度越靠前。
        let depth = -(v[0] * forward[0] + v[1] * forward[1] + v[2] * forward[2]);
        let px = canonicalize_zero(sanitize_finite_or(center.x + sx * arm_len, 0.0));
        let py = canonicalize_zero(sanitize_finite_or(center.y - sy * arm_len, 0.0));
        ProjectedGizmoAxis {
            axis,
            screen_pos: Vec2::new(px, py),
            depth: canonicalize_zero(sanitize_finite_or(depth, 0.0)),
            radius: if axis.is_positive() { pos_r } else { neg_r },
        }
    });

    projected.sort_by(|a, b| {
        a.depth.total_cmp(&b.depth).then_with(|| {
            a.axis
                .tie_break_priority()
                .cmp(&b.axis.tie_break_priority())
        })
    });
    projected
}

/// 测试屏幕坐标 `pos` 命中的最前侧方向轴端（未命中、退化矩形或非有限输入均返回 `None`）。
#[must_use]
pub fn hit_test_gizmo_axis(gizmo_rect: Rect, camera: &OrbitCamera, pos: Vec2) -> Option<GizmoAxis> {
    if !is_valid_rect(gizmo_rect) || !pos.x.is_finite() || !pos.y.is_finite() {
        return None;
    }
    let projected = project_gizmo_axes(gizmo_rect, camera);
    for item in projected.iter().rev() {
        let hit_r = item.radius + 3.0;
        let dx = pos.x - item.screen_pos.x;
        let dy = pos.y - item.screen_pos.y;
        if !dx.is_finite() || !dy.is_finite() {
            continue;
        }
        let dist_sq = dx * dx + dy * dy;
        if dist_sq.is_finite() && dist_sq <= hit_r * hit_r {
            return Some(item.axis);
        }
    }
    None
}

/// 发射 3D 方向轴交互指示器的图元、轴端命中热区与无障碍节点。
#[must_use]
pub fn emit_orientation_gizmo_3d(
    node: u64,
    viewport_rect: Rect,
    desc: &OrientationGizmo3DDesc<'_>,
    state: ControlState,
) -> WidgetOutput {
    let valid_vp = viewport_rect.origin.x.is_finite()
        && viewport_rect.origin.y.is_finite()
        && viewport_rect.size.x.is_finite()
        && viewport_rect.size.y.is_finite()
        && viewport_rect.size.x > 0.0
        && viewport_rect.size.y > 0.0;
    if !valid_vp {
        return WidgetOutput::default();
    }

    let gizmo_rect = desc.gizmo_rect(viewport_rect);
    let center = gizmo_rect.center();
    if !is_valid_rect(gizmo_rect)
        || gizmo_rect.size.x <= 4.0
        || gizmo_rect.size.y <= 4.0
        || !center.x.is_finite()
        || !center.y.is_finite()
    {
        return WidgetOutput::default();
    }

    let opacity = if state.disabled { 0.45 } else { 1.0 };
    let radius = gizmo_rect.size.x.min(gizmo_rect.size.y) * 0.5;
    let mut primitives = Vec::with_capacity(14);
    let mut payloads = Vec::with_capacity(6);
    let mut sub_hits = Vec::with_capacity(6);

    // 1. 圆形浮层底板统一经 `SurfaceChrome::overlay` 解析（响应全局 `SurfaceStyle` 与高对比度降级）。
    let mut chrome = SurfaceChrome::overlay(gizmo_rect, desc.z)
        .with_node(node)
        .with_radius(radius)
        .with_elevation(OverlayElevationTier::Island)
        .with_border_width(1.0)
        .with_opacity(opacity);
    if !(state.disabled || !desc.interactive) {
        if state.phase == PointerPhase::Pressed {
            chrome = chrome.with_border_token(Token::ACCENT);
        } else if state.phase == PointerPhase::Hovered || desc.hovered_axis.is_some() {
            chrome = chrome.with_border_token(Token::OUTLINE_STRONG);
        }
    }

    let projected = project_gizmo_axes(gizmo_rect, &desc.camera);

    // 2. 从中心向三个正方向轴端绘制抗锯齿轴线。
    let line_z = desc.z.saturating_add(1);
    for item in projected.iter().filter(|p| p.axis.is_positive()) {
        let p0 = [center.x, center.y];
        let p2 = [item.screen_pos.x, item.screen_pos.y];
        let mid = [(p0[0] + p2[0]) * 0.5, (p0[1] + p2[1]) * 0.5];
        quad_bezier_stroke(
            p0,
            mid,
            p2,
            2.0,
            item.axis.color_token(),
            0.9 * opacity,
            line_z,
            &mut primitives,
            &mut payloads,
        );
    }

    // 3. Draw all 6 axis tips back-to-front and register per-axis click hit regions.
    let base_dot_z = desc.z.saturating_add(2);
    let mut hovered_ring: Option<(Vec2, f32, Token)> = None;
    for (order_idx, item) in projected.iter().enumerate() {
        let is_hovered = desc.hovered_axis == Some(item.axis);
        let r = if is_hovered {
            item.radius + 2.0
        } else {
            item.radius
        };
        let dot_rect = Rect::new(
            item.screen_pos.x - r,
            item.screen_pos.y - r,
            r * 2.0,
            r * 2.0,
        );
        let dot_z = base_dot_z.saturating_add(order_idx as u16);
        let border_tok = if is_hovered {
            Token::TEXT_PRIMARY
        } else if item.axis.is_positive() {
            Token::SURFACE
        } else {
            item.axis.color_token()
        };
        let fill_tok = if item.axis.is_positive() || is_hovered {
            item.axis.color_token()
        } else {
            Token::SURFACE_SUNKEN
        };
        let dot_alpha = if item.axis.is_positive() || is_hovered {
            opacity
        } else {
            0.82 * opacity
        };

        let mut dot = instance(
            dot_rect,
            [r; 4],
            fill_tok,
            border_tok,
            if is_hovered { 2.0 } else { 1.0 },
            0.0,
            PrimType::RoundedRect,
            SubElement::Content,
            dot_z,
        );
        dot.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(dot_z, dot_alpha);
        primitives.push(dot);

        if is_hovered {
            hovered_ring = Some((item.screen_pos, r + 2.5, item.axis.color_token()));
        }

        if desc.interactive && !state.disabled {
            let hit_r = item.radius + 3.0;
            let hit_rect = Rect::new(
                item.screen_pos.x - hit_r,
                item.screen_pos.y - hit_r,
                hit_r * 2.0,
                hit_r * 2.0,
            );
            sub_hits.push(
                HitRegion::new(
                    item.axis.hit_node(node),
                    CONTROL_LAYER,
                    u32::from(dot_z),
                    hit_rect,
                )
                .with_shape(Shape::Rounded {
                    radii: [hit_r; 4],
                    corner_n: 2.0,
                })
                .with_cursor(CursorKind::Pointer),
            );
        }
    }

    // 4. Constant-shape outer hover halo ring (opacity 0 when idle) for crisp axis highlight feedback.
    let halo_z = base_dot_z.saturating_add(6);
    let (halo_center, halo_r, halo_tok, halo_alpha) = match hovered_ring {
        Some((pos, r, tok)) => (pos, r, tok, 0.65 * opacity),
        None => (center, 1.0, Token::NONE, 0.0),
    };
    let halo_rect = Rect::new(
        halo_center.x - halo_r,
        halo_center.y - halo_r,
        halo_r * 2.0,
        halo_r * 2.0,
    );
    let mut halo = instance(
        halo_rect,
        [halo_r; 4],
        Token::NONE,
        halo_tok,
        1.5,
        0.0,
        PrimType::RoundedRect,
        SubElement::Border,
        halo_z,
    );
    halo.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(halo_z, halo_alpha);
    primitives.push(halo);

    let a11y = A11yNode::new(Role::Group, desc.alt.to_owned(), gizmo_rect).disabled(state.disabled);

    WidgetOutput {
        primitives,
        payloads,
        hit: None,
        sub_hits: sub_hits.into(),
        a11y: Some(a11y),
        focusable: false,
        ..Default::default()
    }
    .with_surface(chrome)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gizmo_axes_map_to_six_view_presets_and_hit_nodes() {
        let base = 1000;
        let expected = [
            (GizmoAxis::PosX, ViewPreset::Right),
            (GizmoAxis::NegX, ViewPreset::Left),
            (GizmoAxis::PosY, ViewPreset::Top),
            (GizmoAxis::NegY, ViewPreset::Bottom),
            (GizmoAxis::PosZ, ViewPreset::Front),
            (GizmoAxis::NegZ, ViewPreset::Back),
        ];
        for (axis, preset) in expected {
            assert_eq!(axis.view_preset(), preset);
            let hn = axis.hit_node(base);
            assert_eq!(GizmoAxis::from_hit_node(base, hn), Some(axis));
        }
        assert_eq!(GizmoAxis::from_hit_node(base, base), None);
        assert_eq!(GizmoAxis::from_hit_node(base, base + 99), None);
    }

    #[test]
    fn front_view_projects_pos_z_closest_and_hit_tests_correctly() {
        let mut cam = OrbitCamera::default();
        cam.snap_to_preset(ViewPreset::Front);
        let viewport = Rect::new(0.0, 0.0, 640.0, 480.0);
        let desc = OrientationGizmo3DDesc::new(cam).with_corner(GizmoCorner::TopRight);
        let gizmo_rect = desc.gizmo_rect(viewport);

        let projected = project_gizmo_axes(gizmo_rect, &cam);
        // 深度排序最后一项为最靠近相机的轴端，正视图下必为 +Z。
        assert_eq!(projected[5].axis, GizmoAxis::PosZ);
        assert_eq!(projected[0].axis, GizmoAxis::NegZ);

        // 点击 +X 轴端应命中 PosX 并映射到 ViewPreset::Right。
        let pos_x = projected
            .iter()
            .find(|p| p.axis == GizmoAxis::PosX)
            .expect("PosX projected");
        assert_eq!(
            hit_test_gizmo_axis(gizmo_rect, &cam, pos_x.screen_pos),
            Some(GizmoAxis::PosX)
        );

        let out = emit_orientation_gizmo_3d(500, viewport, &desc, ControlState::default());
        assert_eq!(out.sub_hits.len(), 6);
        assert!(!out.primitives.is_empty());
    }

    #[test]
    fn gizmo_sanitizes_degenerate_viewports_and_non_finite_camera_inputs() {
        let dirty_cam = OrbitCamera {
            orbit_yaw: f32::NAN,
            orbit_pitch: f32::INFINITY,
            distance: f32::NEG_INFINITY,
            target: [f32::NAN, f32::INFINITY, 0.0],
            ..OrbitCamera::default()
        };
        let desc = OrientationGizmo3DDesc::new(dirty_cam)
            .with_size(f32::NAN)
            .with_margin(f32::NEG_INFINITY);

        let degenerate_rects = [
            Rect::new(0.0, 0.0, 0.0, 0.0),
            Rect::new(0.0, 0.0, 0.0, 480.0),
            Rect::new(0.0, 0.0, 640.0, 0.0),
            Rect::new(-10.0, -10.0, -50.0, 50.0),
            Rect::new(f32::NAN, 0.0, 84.0, 84.0),
            Rect::new(0.0, f32::INFINITY, 84.0, 84.0),
            Rect::new(0.0, 0.0, f32::NAN, f32::INFINITY),
        ];

        for rect in degenerate_rects {
            let g_rect = desc.gizmo_rect(rect);
            assert!(g_rect.origin.x.is_finite() && g_rect.origin.y.is_finite());
            assert!(g_rect.size.x.is_finite() && g_rect.size.y.is_finite());

            let projected = project_gizmo_axes(rect, &dirty_cam);
            for item in projected {
                assert!(item.screen_pos.x.is_finite() && item.screen_pos.y.is_finite());
                assert!(item.depth.is_finite());
                assert!(item.radius.is_finite() && item.radius > 0.0);
            }

            // 退化矩形上点击测试必须确定性返回 None。
            assert_eq!(hit_test_gizmo_axis(rect, &dirty_cam, Vec2::ZERO), None);
            assert_eq!(
                hit_test_gizmo_axis(rect, &dirty_cam, Vec2::new(f32::NAN, 0.0)),
                None
            );

            let out = emit_orientation_gizmo_3d(501, rect, &desc, ControlState::default());
            assert!(out.primitives.is_empty());
            assert!(out.sub_hits.is_empty());
        }
    }

    #[test]
    fn gizmo_projection_and_hit_test_are_bit_deterministic_across_double_runs() {
        let mut cam = OrbitCamera::default();
        cam.orbit([31.0, -14.0], 0.015);
        let gizmo_rect = Rect::new(544.0, 12.0, 84.0, 84.0);

        let run = || {
            let projected = project_gizmo_axes(gizmo_rect, &cam);
            let sample = projected[5].screen_pos;
            let hit = hit_test_gizmo_axis(gizmo_rect, &cam, sample);
            (projected, hit)
        };

        let (p1, h1) = run();
        let (p2, h2) = run();
        assert_eq!(h1, h2);
        for (a, b) in p1.iter().zip(p2.iter()) {
            assert_eq!(a.axis, b.axis);
            assert_eq!(a.screen_pos.x.to_bits(), b.screen_pos.x.to_bits());
            assert_eq!(a.screen_pos.y.to_bits(), b.screen_pos.y.to_bits());
            assert_eq!(a.depth.to_bits(), b.depth.to_bits());
            assert_eq!(a.radius.to_bits(), b.radius.to_bits());
        }
    }
}
