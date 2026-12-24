//! Standalone 3D camera inspector widget (`Viewport3DCameraInspector`).
//!
//! Designed for external sidebars and 280px dock panels (such as the official 3D
//! showcase and 3D inspection tools), providing:
//! - 6 axis-aligned view preset buttons (`Front`, `Back`, `Left`, `Right`, `Top`, `Bottom`);
//! - Projection mode (`Perspective` / `Orthographic`) and up-axis (`YUp` / `ZUp`) toggles;
//! - Slider tracks and step controls for `Yaw` (deg), `Pitch` (deg), `Distance`,
//!   `Target X/Y/Z`, and `FOV` (deg);
//! - Deterministic sub-hit routing helpers that emit [`Viewport3DEvent`] directly for
//!   bounce-free bidirectional synchronization with `Viewport3DState`.

use accesskit::Role;
use unbound_3d_core::{ClipPlaneMode, OrbitCamera, ProjectionMode, UpAxis, ViewPreset};
use unbound_a11y::A11yNode;
use unbound_gpu::data::{GpuPayload, GpuPrimitiveInstance, PrimType, SubElement};
use unbound_input::{CursorKind, HitRegion, Shape};
use unbound_math::{Rect, Vec2};
use unbound_text::GlyphQuad;
use unbound_theme::Token;

use crate::viewport_3d::{VIEWPORT_3D_DEFAULT_Z, Viewport3DEvent};
use unbound_widgets::CONTROL_LAYER;
use unbound_widgets::primitive::{glyphs_with_opacity, instance, outlined, surface};
use unbound_widgets::{ControlState, SurfaceChrome, WidgetOutput};

/// Default logical width of the camera inspector panel (matches 280px side docks).
pub const CAMERA_INSPECTOR_DEFAULT_WIDTH: f32 = 280.0;

/// Default draw-order key for the camera inspector panel.
pub const CAMERA_INSPECTOR_DEFAULT_Z: u16 = VIEWPORT_3D_DEFAULT_Z + 12;

/// Minimum vertical field of view exposed by the inspector slider (degrees).
pub const CAMERA_INSPECTOR_MIN_FOV_DEG: f32 = 15.0;

/// Maximum vertical field of view exposed by the inspector slider (degrees).
pub const CAMERA_INSPECTOR_MAX_FOV_DEG: f32 = 120.0;

/// Default symmetric range (`[-range, +range]`) for target XYZ slider tracks.
pub const CAMERA_INSPECTOR_DEFAULT_TARGET_RANGE: f32 = 10.0;

const PANEL_RADIUS: f32 = 8.0;
const CONTROL_RADIUS: f32 = 4.0;
const PANEL_PADDING: f32 = 10.0;
const SECTION_GAP: f32 = 8.0;
const ITEM_GAP: f32 = 4.0;
const HEADER_HEIGHT: f32 = 18.0;
const CLIP_HEADER_HEIGHT: f32 = 14.0;
const BUTTON_HEIGHT: f32 = 24.0;
const PARAM_ROW_HEIGHT: f32 = 34.0;
const STEP_BUTTON_WIDTH: f32 = 18.0;
const STEP_BUTTON_HEIGHT: f32 = 16.0;
const TRACK_HEIGHT: f32 = 4.0;
const THUMB_DIAMETER: f32 = 10.0;

const YAW_STEP_DEG: f32 = 5.0;
const PITCH_STEP_DEG: f32 = 5.0;
const DISTANCE_STEP_RATIO: f32 = 0.05;
const TARGET_STEP_UNITS: f32 = 0.1;
const FOV_STEP_DEG: f32 = 1.0;
const MIN_SCALE_FLOOR: f32 = 1e-6;
const CLIP_SLIDER_MIN_MAX: f32 = 1e6;
const CLIP_ANTI_INVERSION_RATIO: f32 = 1.01;
const CLIP_STEP_FACTOR: f32 = 1.25;

/// Customizable display labels for [`Viewport3DCameraInspectorDesc`] (English defaults).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Viewport3DCameraInspectorLabels<'a> {
    /// Panel title header.
    pub title: &'a str,
    /// View presets section label.
    pub presets: &'a str,
    /// Front preset button label.
    pub front: &'a str,
    /// Back preset button label.
    pub back: &'a str,
    /// Left preset button label.
    pub left: &'a str,
    /// Right preset button label.
    pub right: &'a str,
    /// Top preset button label.
    pub top: &'a str,
    /// Bottom preset button label.
    pub bottom: &'a str,
    /// Projection toggle row label.
    pub projection: &'a str,
    /// Perspective projection button label.
    pub perspective: &'a str,
    /// Orthographic projection button label.
    pub orthographic: &'a str,
    /// Up-axis toggle row label.
    pub up_axis: &'a str,
    /// Y-up axis button label.
    pub y_up: &'a str,
    /// Z-up axis button label.
    pub z_up: &'a str,
    /// Yaw slider row label.
    pub yaw: &'a str,
    /// Pitch slider row label.
    pub pitch: &'a str,
    /// Distance slider row label.
    pub distance: &'a str,
    /// Target X slider row label.
    pub target_x: &'a str,
    /// Target Y slider row label.
    pub target_y: &'a str,
    /// Target Z slider row label.
    pub target_z: &'a str,
    /// Vertical FOV slider row label.
    pub fov: &'a str,
    /// 裁剪面分区标签。
    pub clip_mode: &'a str,
    /// 自动裁剪模式按钮标签。
    pub clip_auto: &'a str,
    /// 手动裁剪模式按钮标签。
    pub clip_manual: &'a str,
    /// 近裁剪面滑条行标签。
    pub near: &'a str,
    /// 远裁剪面滑条行标签。
    pub far: &'a str,
    /// 重置相机按钮标签。
    pub reset_camera: &'a str,
    /// 近裁剪面防倒挂夹紧内联告警文案。
    pub clip_clamp_near_warning: &'a str,
    /// 远裁剪面防倒挂夹紧内联告警文案。
    pub clip_clamp_far_warning: &'a str,
    /// 角度单位后缀。
    pub unit_deg: &'a str,
    /// 无效/缺失数值占位符。
    pub not_available: &'a str,
}

impl Default for Viewport3DCameraInspectorLabels<'static> {
    fn default() -> Self {
        Self {
            title: "Camera",
            presets: "View Presets",
            front: "Front",
            back: "Back",
            left: "Left",
            right: "Right",
            top: "Top",
            bottom: "Bottom",
            projection: "Projection",
            perspective: "Perspective",
            orthographic: "Orthographic",
            up_axis: "Up Axis",
            y_up: "Y-Up",
            z_up: "Z-Up",
            yaw: "Yaw",
            pitch: "Pitch",
            distance: "Distance",
            target_x: "Target X",
            target_y: "Target Y",
            target_z: "Target Z",
            fov: "FOV",
            clip_mode: "Clip",
            clip_auto: "Auto",
            clip_manual: "Manual",
            near: "Near",
            far: "Far",
            reset_camera: "Reset",
            clip_clamp_near_warning: "Near plane clamped below far plane.",
            clip_clamp_far_warning: "Far plane clamped above near plane.",
            unit_deg: "deg",
            not_available: "--",
        }
    }
}

/// Interactive sub-control parts of [`Viewport3DCameraInspectorDesc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CameraInspectorPart {
    /// Front view preset button.
    PresetFront,
    /// Back view preset button.
    PresetBack,
    /// Left view preset button.
    PresetLeft,
    /// Right view preset button.
    PresetRight,
    /// Top view preset button.
    PresetTop,
    /// Bottom view preset button.
    PresetBottom,
    /// Perspective projection toggle button.
    ProjectionPerspective,
    /// Orthographic projection toggle button.
    ProjectionOrthographic,
    /// Y-Up coordinate axis toggle button.
    UpAxisY,
    /// Z-Up coordinate axis toggle button.
    UpAxisZ,
    /// Decrement yaw button.
    YawDec,
    /// Yaw slider track.
    YawTrack,
    /// Increment yaw button.
    YawInc,
    /// Decrement pitch button.
    PitchDec,
    /// Pitch slider track.
    PitchTrack,
    /// Increment pitch button.
    PitchInc,
    /// Decrement distance button.
    DistanceDec,
    /// Distance slider track.
    DistanceTrack,
    /// Increment distance button.
    DistanceInc,
    /// Decrement target X button.
    TargetXDec,
    /// Target X slider track.
    TargetXTrack,
    /// Increment target X button.
    TargetXInc,
    /// Decrement target Y button.
    TargetYDec,
    /// Target Y slider track.
    TargetYTrack,
    /// Increment target Y button.
    TargetYInc,
    /// Decrement target Z button.
    TargetZDec,
    /// Target Z slider track.
    TargetZTrack,
    /// Increment target Z button.
    TargetZInc,
    /// Decrement FOV button.
    FovDec,
    /// FOV slider track.
    FovTrack,
    /// Increment FOV button.
    FovInc,
    /// 自动裁剪模式按钮。
    ClipModeAuto,
    /// 手动裁剪模式按钮。
    ClipModeManual,
    /// 减小近裁剪面按钮。
    ClipNearDec,
    /// 近裁剪面对数滑条轨道。
    ClipNearTrack,
    /// 增大近裁剪面按钮。
    ClipNearInc,
    /// 减小远裁剪面按钮。
    ClipFarDec,
    /// 远裁剪面对数滑条轨道。
    ClipFarTrack,
    /// 增大远裁剪面按钮。
    ClipFarInc,
    /// 面板内重置相机按钮（偏移 40，保持既有 1..=39 偏移不变）。
    ResetCamera,
}

impl CameraInspectorPart {
    /// All 6 view preset button parts in display order.
    pub const PRESETS: [(Self, ViewPreset); 6] = [
        (Self::PresetFront, ViewPreset::Front),
        (Self::PresetBack, ViewPreset::Back),
        (Self::PresetLeft, ViewPreset::Left),
        (Self::PresetRight, ViewPreset::Right),
        (Self::PresetTop, ViewPreset::Top),
        (Self::PresetBottom, ViewPreset::Bottom),
    ];

    /// Deterministic sub-node offset (`1..=31`) added to the inspector base node id.
    #[must_use]
    pub const fn sub_id_offset(self) -> u64 {
        match self {
            Self::PresetFront => 1,
            Self::PresetBack => 2,
            Self::PresetLeft => 3,
            Self::PresetRight => 4,
            Self::PresetTop => 5,
            Self::PresetBottom => 6,
            Self::ProjectionPerspective => 7,
            Self::ProjectionOrthographic => 8,
            Self::UpAxisY => 9,
            Self::UpAxisZ => 10,
            Self::YawDec => 11,
            Self::YawTrack => 12,
            Self::YawInc => 13,
            Self::PitchDec => 14,
            Self::PitchTrack => 15,
            Self::PitchInc => 16,
            Self::DistanceDec => 17,
            Self::DistanceTrack => 18,
            Self::DistanceInc => 19,
            Self::TargetXDec => 20,
            Self::TargetXTrack => 21,
            Self::TargetXInc => 22,
            Self::TargetYDec => 23,
            Self::TargetYTrack => 24,
            Self::TargetYInc => 25,
            Self::TargetZDec => 26,
            Self::TargetZTrack => 27,
            Self::TargetZInc => 28,
            Self::FovDec => 29,
            Self::FovTrack => 30,
            Self::FovInc => 31,
            Self::ClipModeAuto => 32,
            Self::ClipModeManual => 33,
            Self::ClipNearDec => 34,
            Self::ClipNearTrack => 35,
            Self::ClipNearInc => 36,
            Self::ClipFarDec => 37,
            Self::ClipFarTrack => 38,
            Self::ClipFarInc => 39,
            Self::ResetCamera => 40,
        }
    }

    /// Returns the deterministic hit-region node id for this sub-part under `base`.
    #[must_use]
    pub const fn hit_node(self, base: u64) -> u64 {
        base.wrapping_add(self.sub_id_offset())
    }

    /// Resolves a hit-region node id back to its [`CameraInspectorPart`] if it belongs to `base`.
    #[must_use]
    pub const fn from_hit_node(base: u64, hit: u64) -> Option<Self> {
        match hit.wrapping_sub(base) {
            1 => Some(Self::PresetFront),
            2 => Some(Self::PresetBack),
            3 => Some(Self::PresetLeft),
            4 => Some(Self::PresetRight),
            5 => Some(Self::PresetTop),
            6 => Some(Self::PresetBottom),
            7 => Some(Self::ProjectionPerspective),
            8 => Some(Self::ProjectionOrthographic),
            9 => Some(Self::UpAxisY),
            10 => Some(Self::UpAxisZ),
            11 => Some(Self::YawDec),
            12 => Some(Self::YawTrack),
            13 => Some(Self::YawInc),
            14 => Some(Self::PitchDec),
            15 => Some(Self::PitchTrack),
            16 => Some(Self::PitchInc),
            17 => Some(Self::DistanceDec),
            18 => Some(Self::DistanceTrack),
            19 => Some(Self::DistanceInc),
            20 => Some(Self::TargetXDec),
            21 => Some(Self::TargetXTrack),
            22 => Some(Self::TargetXInc),
            23 => Some(Self::TargetYDec),
            24 => Some(Self::TargetYTrack),
            25 => Some(Self::TargetYInc),
            26 => Some(Self::TargetZDec),
            27 => Some(Self::TargetZTrack),
            28 => Some(Self::TargetZInc),
            29 => Some(Self::FovDec),
            30 => Some(Self::FovTrack),
            31 => Some(Self::FovInc),
            32 => Some(Self::ClipModeAuto),
            33 => Some(Self::ClipModeManual),
            34 => Some(Self::ClipNearDec),
            35 => Some(Self::ClipNearTrack),
            36 => Some(Self::ClipNearInc),
            37 => Some(Self::ClipFarDec),
            38 => Some(Self::ClipFarTrack),
            39 => Some(Self::ClipFarInc),
            40 => Some(Self::ResetCamera),
            _ => None,
        }
    }

    /// Returns `true` when this part is a draggable numeric slider track.
    #[must_use]
    pub const fn is_slider_track(self) -> bool {
        matches!(
            self,
            Self::YawTrack
                | Self::PitchTrack
                | Self::DistanceTrack
                | Self::TargetXTrack
                | Self::TargetYTrack
                | Self::TargetZTrack
                | Self::FovTrack
                | Self::ClipNearTrack
                | Self::ClipFarTrack
        )
    }
}

/// Geometry of a single numeric parameter row inside [`CameraInspectorLayout`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraInspectorParamRowLayout {
    /// Full bounding rectangle of the row.
    pub row_rect: Rect,
    /// Bounding rectangle of the decrement (`-`) button.
    pub dec_rect: Rect,
    /// Bounding rectangle of the slider track hit area.
    pub track_rect: Rect,
    /// Bounding rectangle of the increment (`+`) button.
    pub inc_rect: Rect,
}

/// Computed sub-control layout rectangles for [`Viewport3DCameraInspectorDesc`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraInspectorLayout {
    /// Outer panel rectangle.
    pub panel_rect: Rect,
    /// Header title rectangle.
    pub header_rect: Rect,
    /// 6 view preset buttons (`Front`, `Back`, `Left`, `Right`, `Top`, `Bottom`).
    pub preset_rects: [Rect; 6],
    /// Perspective and orthographic toggle button rectangles.
    pub projection_rects: [Rect; 2],
    /// `YUp` and `ZUp` toggle button rectangles.
    pub up_axis_rects: [Rect; 2],
    /// 裁剪面分区标题矩形。
    pub clip_header_rect: Rect,
    /// `Auto` 与 `Manual` 裁剪模式切换按钮矩形。
    pub clip_mode_rects: [Rect; 2],
    /// 数值参数行：`[Yaw, Pitch, Distance, TargetX, TargetY, TargetZ, FOV, Near, Far]`。
    pub param_rows: [CameraInspectorParamRowLayout; 9],
    /// 标题栏右侧重置相机按钮矩形。
    pub reset_button_rect: Rect,
    /// 裁剪面防倒挂内联告警文本矩形。
    pub clip_warning_rect: Rect,
}

impl CameraInspectorLayout {
    /// Returns the hit/visual rectangle for a specific [`CameraInspectorPart`].
    #[must_use]
    pub const fn rect_for_part(&self, part: CameraInspectorPart) -> Rect {
        match part {
            CameraInspectorPart::PresetFront => self.preset_rects[0],
            CameraInspectorPart::PresetBack => self.preset_rects[1],
            CameraInspectorPart::PresetLeft => self.preset_rects[2],
            CameraInspectorPart::PresetRight => self.preset_rects[3],
            CameraInspectorPart::PresetTop => self.preset_rects[4],
            CameraInspectorPart::PresetBottom => self.preset_rects[5],
            CameraInspectorPart::ProjectionPerspective => self.projection_rects[0],
            CameraInspectorPart::ProjectionOrthographic => self.projection_rects[1],
            CameraInspectorPart::UpAxisY => self.up_axis_rects[0],
            CameraInspectorPart::UpAxisZ => self.up_axis_rects[1],
            CameraInspectorPart::YawDec => self.param_rows[0].dec_rect,
            CameraInspectorPart::YawTrack => self.param_rows[0].track_rect,
            CameraInspectorPart::YawInc => self.param_rows[0].inc_rect,
            CameraInspectorPart::PitchDec => self.param_rows[1].dec_rect,
            CameraInspectorPart::PitchTrack => self.param_rows[1].track_rect,
            CameraInspectorPart::PitchInc => self.param_rows[1].inc_rect,
            CameraInspectorPart::DistanceDec => self.param_rows[2].dec_rect,
            CameraInspectorPart::DistanceTrack => self.param_rows[2].track_rect,
            CameraInspectorPart::DistanceInc => self.param_rows[2].inc_rect,
            CameraInspectorPart::TargetXDec => self.param_rows[3].dec_rect,
            CameraInspectorPart::TargetXTrack => self.param_rows[3].track_rect,
            CameraInspectorPart::TargetXInc => self.param_rows[3].inc_rect,
            CameraInspectorPart::TargetYDec => self.param_rows[4].dec_rect,
            CameraInspectorPart::TargetYTrack => self.param_rows[4].track_rect,
            CameraInspectorPart::TargetYInc => self.param_rows[4].inc_rect,
            CameraInspectorPart::TargetZDec => self.param_rows[5].dec_rect,
            CameraInspectorPart::TargetZTrack => self.param_rows[5].track_rect,
            CameraInspectorPart::TargetZInc => self.param_rows[5].inc_rect,
            CameraInspectorPart::FovDec => self.param_rows[6].dec_rect,
            CameraInspectorPart::FovTrack => self.param_rows[6].track_rect,
            CameraInspectorPart::FovInc => self.param_rows[6].inc_rect,
            CameraInspectorPart::ClipModeAuto => self.clip_mode_rects[0],
            CameraInspectorPart::ClipModeManual => self.clip_mode_rects[1],
            CameraInspectorPart::ClipNearDec => self.param_rows[7].dec_rect,
            CameraInspectorPart::ClipNearTrack => self.param_rows[7].track_rect,
            CameraInspectorPart::ClipNearInc => self.param_rows[7].inc_rect,
            CameraInspectorPart::ClipFarDec => self.param_rows[8].dec_rect,
            CameraInspectorPart::ClipFarTrack => self.param_rows[8].track_rect,
            CameraInspectorPart::ClipFarInc => self.param_rows[8].inc_rect,
            CameraInspectorPart::ResetCamera => self.reset_button_rect,
        }
    }
}

/// Computes the deterministic sub-control layout for a camera inspector within `rect`.
#[must_use]
pub fn compute_camera_inspector_layout(rect: Rect) -> CameraInspectorLayout {
    let inner_x = rect.origin.x + PANEL_PADDING;
    let inner_w = (rect.size.x - PANEL_PADDING * 2.0).max(60.0);
    let mut y = rect.origin.y + PANEL_PADDING;

    let reset_w = 52.0_f32.min((inner_w * 0.35).max(32.0));
    let header_rect = Rect::new(
        inner_x,
        y,
        (inner_w - reset_w - ITEM_GAP).max(24.0),
        HEADER_HEIGHT,
    );
    let reset_button_rect = Rect::new(
        inner_x + inner_w - reset_w,
        y - 2.0,
        reset_w,
        HEADER_HEIGHT + 4.0,
    );
    y += HEADER_HEIGHT + SECTION_GAP;

    // 3x2 view preset grid.
    let preset_w = ((inner_w - ITEM_GAP * 2.0) / 3.0).max(16.0);
    let mut preset_rects = [Rect::ZERO; 6];
    for (idx, slot) in preset_rects.iter_mut().enumerate() {
        let col = (idx % 3) as f32;
        let row = (idx / 3) as f32;
        *slot = Rect::new(
            inner_x + col * (preset_w + ITEM_GAP),
            y + row * (BUTTON_HEIGHT + ITEM_GAP),
            preset_w,
            BUTTON_HEIGHT,
        );
    }
    y += BUTTON_HEIGHT * 2.0 + ITEM_GAP + SECTION_GAP;

    // Projection 2-segment toggle.
    let half_w = ((inner_w - ITEM_GAP) * 0.5).max(24.0);
    let projection_rects = [
        Rect::new(inner_x, y, half_w, BUTTON_HEIGHT),
        Rect::new(inner_x + half_w + ITEM_GAP, y, half_w, BUTTON_HEIGHT),
    ];
    y += BUTTON_HEIGHT + SECTION_GAP;

    // Up-axis 2-segment toggle.
    let up_axis_rects = [
        Rect::new(inner_x, y, half_w, BUTTON_HEIGHT),
        Rect::new(inner_x + half_w + ITEM_GAP, y, half_w, BUTTON_HEIGHT),
    ];
    y += BUTTON_HEIGHT + SECTION_GAP;

    // 9 行数值参数（前 7 行为相机位姿，后 2 行为 Near / Far 裁剪面）。
    let mut param_rows = [CameraInspectorParamRowLayout {
        row_rect: Rect::ZERO,
        dec_rect: Rect::ZERO,
        track_rect: Rect::ZERO,
        inc_rect: Rect::ZERO,
    }; 9];
    let build_param_row = |y_top: f32| {
        let row_rect = Rect::new(inner_x, y_top, inner_w, PARAM_ROW_HEIGHT);
        let ctrl_y = y_top + (PARAM_ROW_HEIGHT - STEP_BUTTON_HEIGHT);
        let dec_rect = Rect::new(inner_x, ctrl_y, STEP_BUTTON_WIDTH, STEP_BUTTON_HEIGHT);
        let inc_x = inner_x + inner_w - STEP_BUTTON_WIDTH;
        let inc_rect = Rect::new(inc_x, ctrl_y, STEP_BUTTON_WIDTH, STEP_BUTTON_HEIGHT);
        let track_x = dec_rect.origin.x + dec_rect.size.x + ITEM_GAP;
        let track_w = (inc_x - ITEM_GAP - track_x).max(12.0);
        let track_rect = Rect::new(track_x, ctrl_y, track_w, STEP_BUTTON_HEIGHT);
        CameraInspectorParamRowLayout {
            row_rect,
            dec_rect,
            track_rect,
            inc_rect,
        }
    };
    for row in &mut param_rows[..7] {
        *row = build_param_row(y);
        y += PARAM_ROW_HEIGHT + ITEM_GAP;
    }

    // 裁剪面分区标题与 Auto / Manual 两段切换。
    y += SECTION_GAP - ITEM_GAP;
    let clip_header_rect = Rect::new(inner_x, y, inner_w, CLIP_HEADER_HEIGHT);
    y += CLIP_HEADER_HEIGHT + ITEM_GAP;
    let clip_mode_rects = [
        Rect::new(inner_x, y, half_w, BUTTON_HEIGHT),
        Rect::new(inner_x + half_w + ITEM_GAP, y, half_w, BUTTON_HEIGHT),
    ];
    y += BUTTON_HEIGHT + ITEM_GAP;

    for row in &mut param_rows[7..] {
        *row = build_param_row(y);
        y += PARAM_ROW_HEIGHT + ITEM_GAP;
    }

    let clip_warning_rect = Rect::new(inner_x, y, inner_w, CLIP_HEADER_HEIGHT);

    CameraInspectorLayout {
        panel_rect: rect,
        header_rect,
        preset_rects,
        projection_rects,
        up_axis_rects,
        clip_header_rect,
        clip_mode_rects,
        param_rows,
        reset_button_rect,
        clip_warning_rect,
    }
}

/// Descriptor for the standalone [`Viewport3DCameraInspector`] panel.
#[derive(Debug, Clone, PartialEq)]
pub struct Viewport3DCameraInspectorDesc<'a> {
    /// Current authoritative camera snapshot displayed by the inspector.
    pub camera: OrbitCamera,
    /// Customizable English/localized labels.
    pub labels: Viewport3DCameraInspectorLabels<'a>,
    /// Currently hovered sub-control part, if any.
    pub hovered_part: Option<CameraInspectorPart>,
    /// Currently pressed/dragged sub-control part, if any.
    pub active_part: Option<CameraInspectorPart>,
    /// Whether interactive hit regions are emitted.
    pub interactive: bool,
    /// Preferred logical width (default `280.0`).
    pub width: f32,
    /// Symmetric slider range `[-target_range, +target_range]` for Target X/Y/Z.
    pub target_range: f32,
    /// Accessibility label for the inspector group.
    pub alt: &'a str,
    /// Base draw-order key.
    pub z: u16,
    /// 外部显式传入的裁剪面内联告警文案（优先于 `clip_clamp_info` 自动文案）。
    pub clip_warning: Option<&'a str>,
    /// 最近一次手动裁剪面防倒挂校验结果，用于就近内联告警渲染。
    pub clip_clamp_info: Option<ClipPlaneClampInfo>,
}

impl Default for Viewport3DCameraInspectorDesc<'static> {
    fn default() -> Self {
        Self::new(OrbitCamera::default())
    }
}

impl<'a> Viewport3DCameraInspectorDesc<'a> {
    /// Creates a new camera inspector descriptor from the active [`OrbitCamera`].
    #[must_use]
    pub fn new(camera: OrbitCamera) -> Self {
        Self {
            camera,
            labels: Viewport3DCameraInspectorLabels::default(),
            hovered_part: None,
            active_part: None,
            interactive: true,
            width: CAMERA_INSPECTOR_DEFAULT_WIDTH,
            target_range: CAMERA_INSPECTOR_DEFAULT_TARGET_RANGE,
            alt: "3D Camera Inspector",
            z: CAMERA_INSPECTOR_DEFAULT_Z,
            clip_warning: None,
            clip_clamp_info: None,
        }
    }

    /// Sets custom display labels (for i18n customization).
    #[must_use]
    pub const fn with_labels(mut self, labels: Viewport3DCameraInspectorLabels<'a>) -> Self {
        self.labels = labels;
        self
    }

    /// Sets the hovered sub-control part for hover highlight feedback.
    #[must_use]
    pub const fn with_hovered_part(mut self, part: Option<CameraInspectorPart>) -> Self {
        self.hovered_part = part;
        self
    }

    /// Sets the active/pressed sub-control part for drag/press feedback.
    #[must_use]
    pub const fn with_active_part(mut self, part: Option<CameraInspectorPart>) -> Self {
        self.active_part = part;
        self
    }

    /// Enables or disables interactive hit regions.
    #[must_use]
    pub const fn with_interactive(mut self, interactive: bool) -> Self {
        self.interactive = interactive;
        self
    }

    /// Sets the preferred logical width (falls back to `280.0` if non-positive or non-finite).
    #[must_use]
    pub fn with_width(mut self, width: f32) -> Self {
        self.width = if width.is_finite() && width > 0.0 {
            width
        } else {
            CAMERA_INSPECTOR_DEFAULT_WIDTH
        };
        self
    }

    /// Sets the symmetric slider range for Target X/Y/Z.
    #[must_use]
    pub fn with_target_range(mut self, range: f32) -> Self {
        self.target_range = if range.is_finite() && range > 0.0 {
            range
        } else {
            CAMERA_INSPECTOR_DEFAULT_TARGET_RANGE
        };
        self
    }

    /// Sets the accessibility label.
    #[must_use]
    pub const fn with_alt(mut self, alt: &'a str) -> Self {
        self.alt = alt;
        self
    }

    /// Sets the base draw-order key.
    #[must_use]
    pub const fn with_z(mut self, z: u16) -> Self {
        self.z = z;
        self
    }

    /// 设置裁剪面内联告警文案。
    #[must_use]
    pub const fn with_clip_warning(mut self, warning: Option<&'a str>) -> Self {
        self.clip_warning = warning;
        self
    }

    /// 设置最近一次裁剪面防倒挂校验信息。
    #[must_use]
    pub const fn with_clip_clamp_info(mut self, info: Option<ClipPlaneClampInfo>) -> Self {
        self.clip_clamp_info = info;
        self
    }

    /// 解析当前应就近内联显示的裁剪面告警文案（不触发重复 Toast）。
    #[must_use]
    pub const fn clip_warning_text(&self) -> Option<&'a str> {
        if self.clip_warning.is_some() {
            return self.clip_warning;
        }
        match self.clip_clamp_info {
            Some(info) => match info.reason {
                ClipPlaneClampReason::None => None,
                ClipPlaneClampReason::NearClampedBelowFar => {
                    Some(self.labels.clip_clamp_near_warning)
                }
                ClipPlaneClampReason::FarClampedAboveNear => {
                    Some(self.labels.clip_clamp_far_warning)
                }
            },
            None => None,
        }
    }

    /// Returns the preferred logical height required to display all sections without clipping.
    #[must_use]
    pub const fn preferred_height() -> f32 {
        PANEL_PADDING * 2.0
            + HEADER_HEIGHT
            + SECTION_GAP
            + BUTTON_HEIGHT * 2.0
            + ITEM_GAP
            + SECTION_GAP
            + BUTTON_HEIGHT
            + SECTION_GAP
            + BUTTON_HEIGHT
            + SECTION_GAP
            + PARAM_ROW_HEIGHT * 7.0
            + ITEM_GAP * 6.0
            + SECTION_GAP
            + CLIP_HEADER_HEIGHT
            + ITEM_GAP
            + BUTTON_HEIGHT
            + ITEM_GAP
            + PARAM_ROW_HEIGHT * 2.0
            + ITEM_GAP
            + CLIP_HEADER_HEIGHT
            + ITEM_GAP
    }
}

#[inline]
fn normalize_yaw_deg(yaw_rad: f32) -> f32 {
    if !yaw_rad.is_finite() {
        return 0.0;
    }
    let mut deg = yaw_rad.to_degrees() % 360.0;
    if deg > 180.0 {
        deg -= 360.0;
    } else if deg < -180.0 {
        deg += 360.0;
    }
    deg
}

/// 自适应格式化相机距离与裁剪面数值（`< 1e-2` 或 `>= 1e5` 使用简洁科学计数法，常规范围输出去尾零小数）。
#[must_use]
pub fn format_camera_metric(value: f32) -> String {
    if !value.is_finite() {
        return "--".to_owned();
    }
    let abs = value.abs();
    if abs == 0.0 {
        return "0".to_owned();
    }
    if !(1e-2..1e5).contains(&abs) {
        let raw = format!("{value:.2e}");
        if let Some((mantissa, exp)) = raw.split_once('e') {
            let trimmed = mantissa.trim_end_matches('0').trim_end_matches('.');
            return format!("{trimmed}e{exp}");
        }
        return raw;
    }
    let formatted = if abs >= 100.0 {
        format!("{value:.1}")
    } else if abs >= 1.0 {
        format!("{value:.2}")
    } else {
        format!("{value:.3}")
    };
    let trimmed = formatted.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" {
        "0".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// 计算当前相机尺度下 `Near`/`Far` 对数滑块的动态锚定范围 `[1e-6, max(auto_far * 20.0, 1e6)]`。
#[must_use]
pub fn clip_plane_slider_bounds(camera: &OrbitCamera) -> (f32, f32) {
    let mut auto_cam = *camera;
    auto_cam.clip_mode = ClipPlaneMode::Auto;
    let (_, auto_far) = auto_cam.effective_clip_planes();
    let (_, eff_far) = camera.effective_clip_planes();
    let min_clip = MIN_SCALE_FLOOR;
    let mut max_clip = (auto_far * 20.0).max(CLIP_SLIDER_MIN_MAX);
    if eff_far.is_finite() && eff_far > max_clip {
        max_clip = eff_far;
    }
    if !max_clip.is_finite() || max_clip <= min_clip {
        max_clip = CLIP_SLIDER_MIN_MAX;
    }
    (min_clip, max_clip)
}

#[inline]
fn value_to_log_fraction(value: f32, min_val: f32, max_val: f32) -> f32 {
    let lo = f64::from(min_val.max(MIN_SCALE_FLOOR));
    let hi = f64::from(max_val).max(lo * f64::from(CLIP_ANTI_INVERSION_RATIO));
    let v = if value.is_finite() {
        f64::from(value).clamp(lo, hi)
    } else {
        lo
    };
    let log_lo = lo.ln();
    let log_hi = hi.ln();
    ((v.ln() - log_lo) / (log_hi - log_lo)).clamp(0.0, 1.0) as f32
}

#[inline]
fn log_fraction_to_value(fraction: f32, min_val: f32, max_val: f32) -> f32 {
    let lo = f64::from(min_val.max(MIN_SCALE_FLOOR));
    let hi = f64::from(max_val).max(lo * f64::from(CLIP_ANTI_INVERSION_RATIO));
    let t = if fraction.is_finite() {
        f64::from(fraction).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let log_lo = lo.ln();
    let log_hi = hi.ln();
    (log_lo + t * (log_hi - log_lo)).exp() as f32
}

/// 手动裁剪面防倒挂夹紧原因。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ClipPlaneClampReason {
    /// 未发生倒挂夹紧。
    None,
    /// 请求的 `near` 大于等于 `far`（或过近于 `far`），已被夹紧至 `far` 下方。
    NearClampedBelowFar,
    /// 请求的 `far` 小于等于 `near`（或过近于 `near`），已被夹紧至 `near` 上方。
    FarClampedAboveNear,
}

/// 手动裁剪面防倒挂校验与实际生效值。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipPlaneClampInfo {
    /// 最终生效的近裁剪面距离。
    pub near: f32,
    /// 最终生效的远裁剪面距离。
    pub far: f32,
    /// 夹紧原因（未发生夹紧时为 [`ClipPlaneClampReason::None`]）。
    pub reason: ClipPlaneClampReason,
}

impl ClipPlaneClampInfo {
    /// 是否发生了防倒挂夹紧。
    #[must_use]
    pub const fn was_clamped(self) -> bool {
        !matches!(self.reason, ClipPlaneClampReason::None)
    }
}

/// 校验手动输入/拖曳的 `(raw_near, raw_far)`，返回防倒挂后的生效值与原因，避免静默吞值。
#[must_use]
pub fn evaluate_clip_plane_manual(
    camera: &OrbitCamera,
    raw_near: f32,
    raw_far: f32,
) -> ClipPlaneClampInfo {
    let (_, max_clip) = clip_plane_slider_bounds(camera);
    let near_safe = if raw_near.is_finite() {
        raw_near.max(MIN_SCALE_FLOOR)
    } else {
        MIN_SCALE_FLOOR
    };
    let far_safe = if raw_far.is_finite() {
        raw_far.max(MIN_SCALE_FLOOR * CLIP_ANTI_INVERSION_RATIO + MIN_SCALE_FLOOR)
    } else {
        max_clip
    };
    let min_far = near_safe * CLIP_ANTI_INVERSION_RATIO + MIN_SCALE_FLOOR;
    if far_safe < min_far {
        let clamped_far = min_far.max(near_safe + MIN_SCALE_FLOOR);
        return ClipPlaneClampInfo {
            near: near_safe,
            far: clamped_far,
            reason: ClipPlaneClampReason::FarClampedAboveNear,
        };
    }
    ClipPlaneClampInfo {
        near: near_safe,
        far: far_safe,
        reason: ClipPlaneClampReason::None,
    }
}

/// 生成手动调整近裁剪面的事件及防倒挂夹紧状态。
#[must_use]
pub fn make_manual_near_checked(
    camera: &OrbitCamera,
    raw_near: f32,
) -> (Viewport3DEvent, ClipPlaneClampInfo) {
    let (_, eff_far) = camera.effective_clip_planes();
    let safe_far = if eff_far.is_finite() {
        eff_far.max(MIN_SCALE_FLOOR * CLIP_ANTI_INVERSION_RATIO + MIN_SCALE_FLOOR)
    } else {
        CLIP_SLIDER_MIN_MAX
    };
    let max_near = ((safe_far - MIN_SCALE_FLOOR) / CLIP_ANTI_INVERSION_RATIO).max(MIN_SCALE_FLOOR);
    let mut reason = ClipPlaneClampReason::None;
    let near = if raw_near.is_finite() {
        if raw_near > max_near {
            reason = ClipPlaneClampReason::NearClampedBelowFar;
        }
        raw_near.clamp(MIN_SCALE_FLOOR, max_near)
    } else {
        reason = ClipPlaneClampReason::NearClampedBelowFar;
        MIN_SCALE_FLOOR
    };
    let far = safe_far.max(near * CLIP_ANTI_INVERSION_RATIO + MIN_SCALE_FLOOR);
    let info = ClipPlaneClampInfo { near, far, reason };
    (
        Viewport3DEvent::SetClipMode(ClipPlaneMode::Manual { near, far }),
        info,
    )
}

/// 生成手动调整远裁剪面的事件及防倒挂夹紧状态。
#[must_use]
pub fn make_manual_far_checked(
    camera: &OrbitCamera,
    raw_far: f32,
) -> (Viewport3DEvent, ClipPlaneClampInfo) {
    let (eff_near, _) = camera.effective_clip_planes();
    let (_, max_clip) = clip_plane_slider_bounds(camera);
    let safe_near = if eff_near.is_finite() {
        eff_near.max(MIN_SCALE_FLOOR)
    } else {
        MIN_SCALE_FLOOR
    };
    let min_far = safe_near * CLIP_ANTI_INVERSION_RATIO + MIN_SCALE_FLOOR;
    let upper_far = max_clip.max(min_far);
    let mut reason = ClipPlaneClampReason::None;
    let far = if raw_far.is_finite() {
        if raw_far < min_far {
            reason = ClipPlaneClampReason::FarClampedAboveNear;
        }
        raw_far.clamp(min_far, upper_far)
    } else {
        reason = ClipPlaneClampReason::FarClampedAboveNear;
        upper_far
    };
    let info = ClipPlaneClampInfo {
        near: safe_near,
        far,
        reason,
    };
    (
        Viewport3DEvent::SetClipMode(ClipPlaneMode::Manual {
            near: safe_near,
            far,
        }),
        info,
    )
}

#[inline]
fn make_manual_near_event(camera: &OrbitCamera, raw_near: f32) -> Viewport3DEvent {
    make_manual_near_checked(camera, raw_near).0
}

#[inline]
fn make_manual_far_event(camera: &OrbitCamera, raw_far: f32) -> Viewport3DEvent {
    make_manual_far_checked(camera, raw_far).0
}

#[inline]
fn distance_bounds(camera: &OrbitCamera) -> (f32, f32) {
    let c = camera.constraints.sanitized();
    let min_d = c.min_distance.max(MIN_SCALE_FLOOR);
    let max_d = c.max_distance.max(min_d + MIN_SCALE_FLOOR);
    (min_d, max_d)
}

#[inline]
fn pitch_bounds_deg(camera: &OrbitCamera) -> (f32, f32) {
    let c = camera.constraints.sanitized();
    let min_p = c.min_pitch_rad.to_degrees();
    let max_p = c.max_pitch_rad.to_degrees().max(min_p + 1e-3);
    (min_p, max_p)
}

#[inline]
fn track_fraction(pointer_pos: Vec2, track_rect: Rect) -> Option<f32> {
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

#[inline]
fn make_pose_event(
    camera: &OrbitCamera,
    yaw: f32,
    pitch: f32,
    distance: f32,
    target: [f32; 3],
    fov_y_rad: f32,
) -> Viewport3DEvent {
    let c = camera.constraints.sanitized();
    Viewport3DEvent::SetCameraPose {
        yaw,
        pitch: pitch.clamp(c.min_pitch_rad, c.max_pitch_rad),
        distance: distance.clamp(c.min_distance, c.max_distance),
        target,
        fov_y_rad: fov_y_rad.clamp(
            CAMERA_INSPECTOR_MIN_FOV_DEG.to_radians(),
            CAMERA_INSPECTOR_MAX_FOV_DEG.to_radians(),
        ),
    }
}

/// Maps a continuous pointer drag on a slider track part to a [`Viewport3DEvent`].
#[must_use]
pub fn camera_inspector_drag_event(
    part: CameraInspectorPart,
    pointer_pos: Vec2,
    rect: Rect,
    camera: &OrbitCamera,
) -> Option<Viewport3DEvent> {
    camera_inspector_drag_event_with_target_range(
        part,
        pointer_pos,
        rect,
        camera,
        CAMERA_INSPECTOR_DEFAULT_TARGET_RANGE,
    )
}

/// Maps a continuous pointer drag on a slider track part to a [`Viewport3DEvent`] using a custom `target_range`.
#[must_use]
pub fn camera_inspector_drag_event_with_target_range(
    part: CameraInspectorPart,
    pointer_pos: Vec2,
    rect: Rect,
    camera: &OrbitCamera,
    target_range: f32,
) -> Option<Viewport3DEvent> {
    if !part.is_slider_track() {
        return None;
    }
    let layout = compute_camera_inspector_layout(rect);
    camera_inspector_drag_event_with_layout(part, pointer_pos, &layout, camera, target_range)
}

/// 复用预计算的 [`CameraInspectorLayout`] 将滑块轨道上的连续指针拖曳映射为 [`Viewport3DEvent`]，
/// 避免高频 `PointerMove` 采样期间重复计算整个面板布局。
#[must_use]
pub fn camera_inspector_drag_event_with_layout(
    part: CameraInspectorPart,
    pointer_pos: Vec2,
    layout: &CameraInspectorLayout,
    camera: &OrbitCamera,
    target_range: f32,
) -> Option<Viewport3DEvent> {
    if !part.is_slider_track() {
        return None;
    }
    let track_rect = layout.rect_for_part(part);
    let t = track_fraction(pointer_pos, track_rect)?;
    let range = if target_range.is_finite() && target_range > 0.0 {
        target_range
    } else {
        CAMERA_INSPECTOR_DEFAULT_TARGET_RANGE
    };

    match part {
        CameraInspectorPart::YawTrack => {
            let yaw = (-180.0 + t * 360.0).to_radians();
            Some(make_pose_event(
                camera,
                yaw,
                camera.orbit_pitch,
                camera.distance,
                camera.target,
                camera.fov_y_rad,
            ))
        }
        CameraInspectorPart::PitchTrack => {
            let (min_p, max_p) = pitch_bounds_deg(camera);
            let pitch = (min_p + t * (max_p - min_p)).to_radians();
            Some(make_pose_event(
                camera,
                camera.orbit_yaw,
                pitch,
                camera.distance,
                camera.target,
                camera.fov_y_rad,
            ))
        }
        CameraInspectorPart::DistanceTrack => {
            let (min_d, max_d) = distance_bounds(camera);
            let dist = min_d + t * (max_d - min_d);
            Some(make_pose_event(
                camera,
                camera.orbit_yaw,
                camera.orbit_pitch,
                dist,
                camera.target,
                camera.fov_y_rad,
            ))
        }
        CameraInspectorPart::TargetXTrack => {
            let mut target = camera.target;
            target[0] = -range + t * (range * 2.0);
            Some(make_pose_event(
                camera,
                camera.orbit_yaw,
                camera.orbit_pitch,
                camera.distance,
                target,
                camera.fov_y_rad,
            ))
        }
        CameraInspectorPart::TargetYTrack => {
            let mut target = camera.target;
            target[1] = -range + t * (range * 2.0);
            Some(make_pose_event(
                camera,
                camera.orbit_yaw,
                camera.orbit_pitch,
                camera.distance,
                target,
                camera.fov_y_rad,
            ))
        }
        CameraInspectorPart::TargetZTrack => {
            let mut target = camera.target;
            target[2] = -range + t * (range * 2.0);
            Some(make_pose_event(
                camera,
                camera.orbit_yaw,
                camera.orbit_pitch,
                camera.distance,
                target,
                camera.fov_y_rad,
            ))
        }
        CameraInspectorPart::FovTrack => {
            let fov_deg = CAMERA_INSPECTOR_MIN_FOV_DEG
                + t * (CAMERA_INSPECTOR_MAX_FOV_DEG - CAMERA_INSPECTOR_MIN_FOV_DEG);
            Some(make_pose_event(
                camera,
                camera.orbit_yaw,
                camera.orbit_pitch,
                camera.distance,
                camera.target,
                fov_deg.to_radians(),
            ))
        }
        CameraInspectorPart::ClipNearTrack => {
            let (min_clip, max_clip) = clip_plane_slider_bounds(camera);
            let raw_near = log_fraction_to_value(t, min_clip, max_clip);
            Some(make_manual_near_event(camera, raw_near))
        }
        CameraInspectorPart::ClipFarTrack => {
            let (min_clip, max_clip) = clip_plane_slider_bounds(camera);
            let raw_far = log_fraction_to_value(t, min_clip, max_clip);
            Some(make_manual_far_event(camera, raw_far))
        }
        _ => None,
    }
}

/// Maps a click or pointer interaction on a sub-hit node of [`Viewport3DCameraInspectorDesc`]
/// directly to a [`Viewport3DEvent`].
#[must_use]
pub fn camera_inspector_event_for_hit(
    base: u64,
    hit_node: u64,
    pointer_pos: Vec2,
    rect: Rect,
    camera: &OrbitCamera,
) -> Option<Viewport3DEvent> {
    let part = CameraInspectorPart::from_hit_node(base, hit_node)?;
    if part.is_slider_track() {
        return camera_inspector_drag_event(part, pointer_pos, rect, camera);
    }

    let (min_d, max_d) = distance_bounds(camera);
    let dist_step = ((max_d - min_d) * DISTANCE_STEP_RATIO).max(MIN_SCALE_FLOOR);

    match part {
        CameraInspectorPart::PresetFront => Some(Viewport3DEvent::SnapPreset(ViewPreset::Front)),
        CameraInspectorPart::PresetBack => Some(Viewport3DEvent::SnapPreset(ViewPreset::Back)),
        CameraInspectorPart::PresetLeft => Some(Viewport3DEvent::SnapPreset(ViewPreset::Left)),
        CameraInspectorPart::PresetRight => Some(Viewport3DEvent::SnapPreset(ViewPreset::Right)),
        CameraInspectorPart::PresetTop => Some(Viewport3DEvent::SnapPreset(ViewPreset::Top)),
        CameraInspectorPart::PresetBottom => Some(Viewport3DEvent::SnapPreset(ViewPreset::Bottom)),
        CameraInspectorPart::ProjectionPerspective => {
            Some(Viewport3DEvent::SetProjection(ProjectionMode::Perspective))
        }
        CameraInspectorPart::ProjectionOrthographic => {
            Some(Viewport3DEvent::SetProjection(ProjectionMode::Orthographic))
        }
        CameraInspectorPart::UpAxisY => Some(Viewport3DEvent::SetUpAxis(UpAxis::YUp)),
        CameraInspectorPart::UpAxisZ => Some(Viewport3DEvent::SetUpAxis(UpAxis::ZUp)),
        CameraInspectorPart::YawDec => Some(make_pose_event(
            camera,
            camera.orbit_yaw - YAW_STEP_DEG.to_radians(),
            camera.orbit_pitch,
            camera.distance,
            camera.target,
            camera.fov_y_rad,
        )),
        CameraInspectorPart::YawInc => Some(make_pose_event(
            camera,
            camera.orbit_yaw + YAW_STEP_DEG.to_radians(),
            camera.orbit_pitch,
            camera.distance,
            camera.target,
            camera.fov_y_rad,
        )),
        CameraInspectorPart::PitchDec => Some(make_pose_event(
            camera,
            camera.orbit_yaw,
            camera.orbit_pitch - PITCH_STEP_DEG.to_radians(),
            camera.distance,
            camera.target,
            camera.fov_y_rad,
        )),
        CameraInspectorPart::PitchInc => Some(make_pose_event(
            camera,
            camera.orbit_yaw,
            camera.orbit_pitch + PITCH_STEP_DEG.to_radians(),
            camera.distance,
            camera.target,
            camera.fov_y_rad,
        )),
        CameraInspectorPart::DistanceDec => Some(make_pose_event(
            camera,
            camera.orbit_yaw,
            camera.orbit_pitch,
            camera.distance - dist_step,
            camera.target,
            camera.fov_y_rad,
        )),
        CameraInspectorPart::DistanceInc => Some(make_pose_event(
            camera,
            camera.orbit_yaw,
            camera.orbit_pitch,
            camera.distance + dist_step,
            camera.target,
            camera.fov_y_rad,
        )),
        CameraInspectorPart::TargetXDec => {
            let mut target = camera.target;
            target[0] -= TARGET_STEP_UNITS;
            Some(make_pose_event(
                camera,
                camera.orbit_yaw,
                camera.orbit_pitch,
                camera.distance,
                target,
                camera.fov_y_rad,
            ))
        }
        CameraInspectorPart::TargetXInc => {
            let mut target = camera.target;
            target[0] += TARGET_STEP_UNITS;
            Some(make_pose_event(
                camera,
                camera.orbit_yaw,
                camera.orbit_pitch,
                camera.distance,
                target,
                camera.fov_y_rad,
            ))
        }
        CameraInspectorPart::TargetYDec => {
            let mut target = camera.target;
            target[1] -= TARGET_STEP_UNITS;
            Some(make_pose_event(
                camera,
                camera.orbit_yaw,
                camera.orbit_pitch,
                camera.distance,
                target,
                camera.fov_y_rad,
            ))
        }
        CameraInspectorPart::TargetYInc => {
            let mut target = camera.target;
            target[1] += TARGET_STEP_UNITS;
            Some(make_pose_event(
                camera,
                camera.orbit_yaw,
                camera.orbit_pitch,
                camera.distance,
                target,
                camera.fov_y_rad,
            ))
        }
        CameraInspectorPart::TargetZDec => {
            let mut target = camera.target;
            target[2] -= TARGET_STEP_UNITS;
            Some(make_pose_event(
                camera,
                camera.orbit_yaw,
                camera.orbit_pitch,
                camera.distance,
                target,
                camera.fov_y_rad,
            ))
        }
        CameraInspectorPart::TargetZInc => {
            let mut target = camera.target;
            target[2] += TARGET_STEP_UNITS;
            Some(make_pose_event(
                camera,
                camera.orbit_yaw,
                camera.orbit_pitch,
                camera.distance,
                target,
                camera.fov_y_rad,
            ))
        }
        CameraInspectorPart::FovDec => Some(make_pose_event(
            camera,
            camera.orbit_yaw,
            camera.orbit_pitch,
            camera.distance,
            camera.target,
            camera.fov_y_rad - FOV_STEP_DEG.to_radians(),
        )),
        CameraInspectorPart::FovInc => Some(make_pose_event(
            camera,
            camera.orbit_yaw,
            camera.orbit_pitch,
            camera.distance,
            camera.target,
            camera.fov_y_rad + FOV_STEP_DEG.to_radians(),
        )),
        CameraInspectorPart::ClipModeAuto => {
            Some(Viewport3DEvent::SetClipMode(ClipPlaneMode::Auto))
        }
        CameraInspectorPart::ClipModeManual => {
            let (near, far) = camera.effective_clip_planes();
            Some(Viewport3DEvent::SetClipMode(ClipPlaneMode::Manual {
                near,
                far,
            }))
        }
        CameraInspectorPart::ClipNearDec => {
            let (eff_near, _) = camera.effective_clip_planes();
            Some(make_manual_near_event(camera, eff_near / CLIP_STEP_FACTOR))
        }
        CameraInspectorPart::ClipNearInc => {
            let (eff_near, _) = camera.effective_clip_planes();
            Some(make_manual_near_event(camera, eff_near * CLIP_STEP_FACTOR))
        }
        CameraInspectorPart::ClipFarDec => {
            let (_, eff_far) = camera.effective_clip_planes();
            Some(make_manual_far_event(camera, eff_far / CLIP_STEP_FACTOR))
        }
        CameraInspectorPart::ClipFarInc => {
            let (_, eff_far) = camera.effective_clip_planes();
            Some(make_manual_far_event(camera, eff_far * CLIP_STEP_FACTOR))
        }
        CameraInspectorPart::ResetCamera => Some(Viewport3DEvent::ResetCamera),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_inspector_button<F>(
    node: u64,
    desc: &Viewport3DCameraInspectorDesc<'_>,
    part: CameraInspectorPart,
    btn_rect: Rect,
    label: &str,
    selected: bool,
    opacity: f32,
    ctrl_z: u16,
    fg_z: u16,
    active_interactive: bool,
    primitives: &mut Vec<GpuPrimitiveInstance>,
    payloads: &mut Vec<GpuPayload>,
    sub_hits: &mut Vec<HitRegion>,
    shape: &mut F,
) where
    F: FnMut(&str, Vec2, f32) -> Vec<GlyphQuad>,
{
    let is_hovered = desc.hovered_part == Some(part);
    let is_active = desc.active_part == Some(part);
    // 选中态采用 `Token::PRIMARY_SOFT` 柔底 + 2px 底部 `Token::PRIMARY` 激活指示条，
    // 避免同一检视器内同时出现多个实心 Accent 主按钮。
    let (fill, border, text_tok) = if selected {
        (Token::PRIMARY_SOFT, Token::PRIMARY, Token::TEXT_PRIMARY)
    } else if is_active {
        (Token::PRESSED, Token::OUTLINE_STRONG, Token::TEXT_PRIMARY)
    } else if is_hovered {
        (Token::HOVER, Token::OUTLINE_STRONG, Token::TEXT_PRIMARY)
    } else {
        (Token::SURFACE_SUNKEN, Token::OUTLINE, Token::TEXT_PRIMARY)
    };
    let mut bg = outlined(btn_rect, CONTROL_RADIUS, fill, border, 1.0, 0.0, ctrl_z);
    bg.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(ctrl_z, opacity);
    primitives.push(bg);
    if selected {
        let bar_w = (btn_rect.width() - 12.0).max(4.0);
        let bar_rect = Rect::new(
            btn_rect.origin.x + (btn_rect.width() - bar_w) * 0.5,
            btn_rect.max().y - 2.0,
            bar_w,
            2.0,
        );
        let mut indicator = surface(bar_rect, 1.0, Token::PRIMARY, fg_z);
        indicator.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(fg_z, opacity);
        primitives.push(indicator);
    }

    let text_origin = Vec2::new(
        btn_rect.origin.x + 6.0,
        btn_rect.origin.y + (btn_rect.size.y - 11.0) * 0.5,
    );
    let quads = shape(label, text_origin, 11.0);
    glyphs_with_opacity(&quads, text_tok, opacity, fg_z, primitives, payloads);

    if active_interactive {
        sub_hits.push(
            HitRegion::new(
                part.hit_node(node),
                CONTROL_LAYER,
                u32::from(fg_z),
                btn_rect,
            )
            .with_shape(Shape::Rounded {
                radii: [CONTROL_RADIUS; 4],
                corner_n: 2.0,
            })
            .with_cursor(CursorKind::Pointer),
        );
    }
}

/// Emits the standalone [`Viewport3DCameraInspector`] widget without glyph shaping.
#[must_use]
pub fn emit_viewport_3d_camera_inspector(
    node: u64,
    rect: Rect,
    desc: &Viewport3DCameraInspectorDesc<'_>,
    state: ControlState,
) -> WidgetOutput {
    emit_viewport_3d_camera_inspector_with_shaper(node, rect, desc, state, |_, _, _| Vec::new())
}

/// Emits the standalone [`Viewport3DCameraInspector`] widget with an external glyph shaper
/// for crisp labels and numeric camera readouts.
#[must_use]
pub fn emit_viewport_3d_camera_inspector_with_shaper<F>(
    node: u64,
    rect: Rect,
    desc: &Viewport3DCameraInspectorDesc<'_>,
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
    let layout = compute_camera_inspector_layout(rect);
    let base_z = desc.z;
    let ctrl_z = base_z.saturating_add(1);
    let fg_z = base_z.saturating_add(2);

    let mut primitives = Vec::with_capacity(80);
    let mut payloads: Vec<GpuPayload> = Vec::new();
    let mut sub_hits = Vec::with_capacity(40);

    // 检视器外框容器统一经 `SurfaceChrome::card` 解析，响应全局 `SurfaceStyle` 与高对比度降级。
    let chrome = SurfaceChrome::card(rect, base_z)
        .with_node(node)
        .with_radius(PANEL_RADIUS)
        .with_border_width(1.0)
        .with_opacity(opacity);

    // Header text.
    let title_quads = shape(desc.labels.title, layout.header_rect.origin, 12.0);
    glyphs_with_opacity(
        &title_quads,
        Token::TEXT_PRIMARY,
        opacity,
        fg_z,
        &mut primitives,
        &mut payloads,
    );

    let active_interactive = desc.interactive && !state.disabled;

    // 标题栏右侧重置相机按钮。
    emit_inspector_button(
        node,
        desc,
        CameraInspectorPart::ResetCamera,
        layout.reset_button_rect,
        desc.labels.reset_camera,
        false,
        opacity,
        ctrl_z,
        fg_z,
        active_interactive,
        &mut primitives,
        &mut payloads,
        &mut sub_hits,
        &mut shape,
    );

    // 1. 6 view preset buttons.
    let preset_labels = [
        desc.labels.front,
        desc.labels.back,
        desc.labels.left,
        desc.labels.right,
        desc.labels.top,
        desc.labels.bottom,
    ];
    for (idx, (part, preset)) in CameraInspectorPart::PRESETS.iter().enumerate() {
        let (py, pp) = preset.yaw_pitch_for_axis(desc.camera.up_axis);
        let is_aligned = (desc.camera.orbit_yaw - py).abs() < 1e-2
            && (desc.camera.orbit_pitch - pp).abs() < 1e-2;
        emit_inspector_button(
            node,
            desc,
            *part,
            layout.preset_rects[idx],
            preset_labels[idx],
            is_aligned,
            opacity,
            ctrl_z,
            fg_z,
            active_interactive,
            &mut primitives,
            &mut payloads,
            &mut sub_hits,
            &mut shape,
        );
    }

    // 2. Projection mode toggle.
    emit_inspector_button(
        node,
        desc,
        CameraInspectorPart::ProjectionPerspective,
        layout.projection_rects[0],
        desc.labels.perspective,
        desc.camera.projection == ProjectionMode::Perspective,
        opacity,
        ctrl_z,
        fg_z,
        active_interactive,
        &mut primitives,
        &mut payloads,
        &mut sub_hits,
        &mut shape,
    );
    emit_inspector_button(
        node,
        desc,
        CameraInspectorPart::ProjectionOrthographic,
        layout.projection_rects[1],
        desc.labels.orthographic,
        desc.camera.projection == ProjectionMode::Orthographic,
        opacity,
        ctrl_z,
        fg_z,
        active_interactive,
        &mut primitives,
        &mut payloads,
        &mut sub_hits,
        &mut shape,
    );

    // 3. Up-axis toggle.
    emit_inspector_button(
        node,
        desc,
        CameraInspectorPart::UpAxisY,
        layout.up_axis_rects[0],
        desc.labels.y_up,
        desc.camera.up_axis == UpAxis::YUp,
        opacity,
        ctrl_z,
        fg_z,
        active_interactive,
        &mut primitives,
        &mut payloads,
        &mut sub_hits,
        &mut shape,
    );
    emit_inspector_button(
        node,
        desc,
        CameraInspectorPart::UpAxisZ,
        layout.up_axis_rects[1],
        desc.labels.z_up,
        desc.camera.up_axis == UpAxis::ZUp,
        opacity,
        ctrl_z,
        fg_z,
        active_interactive,
        &mut primitives,
        &mut payloads,
        &mut sub_hits,
        &mut shape,
    );

    // 4. 裁剪面分区标题与 Auto / Manual 切换。
    let clip_header_quads = shape(desc.labels.clip_mode, layout.clip_header_rect.origin, 11.0);
    glyphs_with_opacity(
        &clip_header_quads,
        Token::TEXT_SECONDARY,
        opacity,
        fg_z,
        &mut primitives,
        &mut payloads,
    );
    emit_inspector_button(
        node,
        desc,
        CameraInspectorPart::ClipModeAuto,
        layout.clip_mode_rects[0],
        desc.labels.clip_auto,
        matches!(desc.camera.clip_mode, ClipPlaneMode::Auto),
        opacity,
        ctrl_z,
        fg_z,
        active_interactive,
        &mut primitives,
        &mut payloads,
        &mut sub_hits,
        &mut shape,
    );
    emit_inspector_button(
        node,
        desc,
        CameraInspectorPart::ClipModeManual,
        layout.clip_mode_rects[1],
        desc.labels.clip_manual,
        matches!(desc.camera.clip_mode, ClipPlaneMode::Manual { .. }),
        opacity,
        ctrl_z,
        fg_z,
        active_interactive,
        &mut primitives,
        &mut payloads,
        &mut sub_hits,
        &mut shape,
    );

    // 5. 9 行数值滑条（位姿 7 行 + Near/Far 对数滑条 2 行）。
    let yaw_deg = normalize_yaw_deg(desc.camera.orbit_yaw);
    let pitch_deg = desc.camera.orbit_pitch.to_degrees();
    let (min_p, max_p) = pitch_bounds_deg(&desc.camera);
    let (min_d, max_d) = distance_bounds(&desc.camera);
    let fov_deg = desc.camera.fov_y_rad.to_degrees();
    let (eff_near, eff_far) = desc.camera.effective_clip_planes();
    let (min_clip, max_clip) = clip_plane_slider_bounds(&desc.camera);
    let range = if desc.target_range.is_finite() && desc.target_range > 0.0 {
        desc.target_range
    } else {
        CAMERA_INSPECTOR_DEFAULT_TARGET_RANGE
    };

    let rows: [(
        &str,
        String,
        f32,
        CameraInspectorPart,
        CameraInspectorPart,
        CameraInspectorPart,
    ); 9] = [
        (
            desc.labels.yaw,
            format!("{yaw_deg:.1} {}", desc.labels.unit_deg),
            ((yaw_deg + 180.0) / 360.0).clamp(0.0, 1.0),
            CameraInspectorPart::YawDec,
            CameraInspectorPart::YawTrack,
            CameraInspectorPart::YawInc,
        ),
        (
            desc.labels.pitch,
            format!("{pitch_deg:.1} {}", desc.labels.unit_deg),
            ((pitch_deg - min_p) / (max_p - min_p)).clamp(0.0, 1.0),
            CameraInspectorPart::PitchDec,
            CameraInspectorPart::PitchTrack,
            CameraInspectorPart::PitchInc,
        ),
        (
            desc.labels.distance,
            format_camera_metric(desc.camera.distance),
            ((desc.camera.distance - min_d) / (max_d - min_d)).clamp(0.0, 1.0),
            CameraInspectorPart::DistanceDec,
            CameraInspectorPart::DistanceTrack,
            CameraInspectorPart::DistanceInc,
        ),
        (
            desc.labels.target_x,
            format!("{:.2}", desc.camera.target[0]),
            ((desc.camera.target[0] + range) / (range * 2.0)).clamp(0.0, 1.0),
            CameraInspectorPart::TargetXDec,
            CameraInspectorPart::TargetXTrack,
            CameraInspectorPart::TargetXInc,
        ),
        (
            desc.labels.target_y,
            format!("{:.2}", desc.camera.target[1]),
            ((desc.camera.target[1] + range) / (range * 2.0)).clamp(0.0, 1.0),
            CameraInspectorPart::TargetYDec,
            CameraInspectorPart::TargetYTrack,
            CameraInspectorPart::TargetYInc,
        ),
        (
            desc.labels.target_z,
            format!("{:.2}", desc.camera.target[2]),
            ((desc.camera.target[2] + range) / (range * 2.0)).clamp(0.0, 1.0),
            CameraInspectorPart::TargetZDec,
            CameraInspectorPart::TargetZTrack,
            CameraInspectorPart::TargetZInc,
        ),
        (
            desc.labels.fov,
            format!("{fov_deg:.1} {}", desc.labels.unit_deg),
            ((fov_deg - CAMERA_INSPECTOR_MIN_FOV_DEG)
                / (CAMERA_INSPECTOR_MAX_FOV_DEG - CAMERA_INSPECTOR_MIN_FOV_DEG))
                .clamp(0.0, 1.0),
            CameraInspectorPart::FovDec,
            CameraInspectorPart::FovTrack,
            CameraInspectorPart::FovInc,
        ),
        (
            desc.labels.near,
            format_camera_metric(eff_near),
            value_to_log_fraction(eff_near, min_clip, max_clip),
            CameraInspectorPart::ClipNearDec,
            CameraInspectorPart::ClipNearTrack,
            CameraInspectorPart::ClipNearInc,
        ),
        (
            desc.labels.far,
            format_camera_metric(eff_far),
            value_to_log_fraction(eff_far, min_clip, max_clip),
            CameraInspectorPart::ClipFarDec,
            CameraInspectorPart::ClipFarTrack,
            CameraInspectorPart::ClipFarInc,
        ),
    ];

    for (idx, (label, value_text, frac, dec_part, track_part, inc_part)) in rows.iter().enumerate()
    {
        let row_layout = layout.param_rows[idx];
        let label_quads = shape(label, row_layout.row_rect.origin, 11.0);
        glyphs_with_opacity(
            &label_quads,
            Token::TEXT_SECONDARY,
            opacity,
            fg_z,
            &mut primitives,
            &mut payloads,
        );
        let value_origin = Vec2::new(
            row_layout.row_rect.origin.x + row_layout.row_rect.size.x - 64.0,
            row_layout.row_rect.origin.y,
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

        // Step buttons `-` and `+`.
        emit_inspector_button(
            node,
            desc,
            *dec_part,
            row_layout.dec_rect,
            "-",
            false,
            opacity,
            ctrl_z,
            fg_z,
            active_interactive,
            &mut primitives,
            &mut payloads,
            &mut sub_hits,
            &mut shape,
        );
        emit_inspector_button(
            node,
            desc,
            *inc_part,
            row_layout.inc_rect,
            "+",
            false,
            opacity,
            ctrl_z,
            fg_z,
            active_interactive,
            &mut primitives,
            &mut payloads,
            &mut sub_hits,
            &mut shape,
        );

        // Slider track + active fill + thumb.
        let tr = row_layout.track_rect;
        let track_y = tr.origin.y + (tr.size.y - TRACK_HEIGHT) * 0.5;
        let track_bar = Rect::new(tr.origin.x, track_y, tr.size.x, TRACK_HEIGHT);
        let mut bg_track = surface(track_bar, TRACK_HEIGHT * 0.5, Token::CONTROL_TRACK, ctrl_z);
        bg_track.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(ctrl_z, opacity);
        primitives.push(bg_track);

        let fill_w = (tr.size.x * *frac).max(0.0);
        if fill_w > 0.5 {
            let fill_bar = Rect::new(tr.origin.x, track_y, fill_w, TRACK_HEIGHT);
            let mut fill_prim = surface(fill_bar, TRACK_HEIGHT * 0.5, Token::ACCENT, fg_z);
            fill_prim.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(fg_z, opacity);
            primitives.push(fill_prim);
        }

        let thumb_cx = tr.origin.x + tr.size.x * *frac;
        let thumb_cy = tr.origin.y + tr.size.y * 0.5;
        let is_track_hot =
            desc.hovered_part == Some(*track_part) || desc.active_part == Some(*track_part);
        let thumb_r = if is_track_hot {
            THUMB_DIAMETER * 0.5 + 1.0
        } else {
            THUMB_DIAMETER * 0.5
        };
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
                    track_part.hit_node(node),
                    CONTROL_LAYER,
                    u32::from(fg_z),
                    tr,
                )
                .with_shape(Shape::Rect)
                .with_cursor(CursorKind::Pointer),
            );
        }
    }

    // 6. 裁剪面防倒挂夹紧就近内联告警（不重复触发 Toast）。
    if let Some(warning_text) = desc.clip_warning_text() {
        let warn_quads = shape(warning_text, layout.clip_warning_rect.origin, 10.5);
        glyphs_with_opacity(
            &warn_quads,
            Token::WARNING,
            opacity,
            fg_z,
            &mut primitives,
            &mut payloads,
        );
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
    .with_surface(chrome)
}
