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

pub const CAMERA_INSPECTOR_DEFAULT_WIDTH: f32 = 280.0;

pub const CAMERA_INSPECTOR_DEFAULT_Z: u16 = VIEWPORT_3D_DEFAULT_Z + 12;

pub const CAMERA_INSPECTOR_MIN_FOV_DEG: f32 = 15.0;

pub const CAMERA_INSPECTOR_MAX_FOV_DEG: f32 = 120.0;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Viewport3DCameraInspectorLabels<'a> {
    pub title: &'a str,
    pub presets: &'a str,
    pub front: &'a str,
    pub back: &'a str,
    pub left: &'a str,
    pub right: &'a str,
    pub top: &'a str,
    pub bottom: &'a str,
    pub projection: &'a str,
    pub perspective: &'a str,
    pub orthographic: &'a str,
    pub up_axis: &'a str,
    pub y_up: &'a str,
    pub z_up: &'a str,
    pub yaw: &'a str,
    pub pitch: &'a str,
    pub distance: &'a str,
    pub target_x: &'a str,
    pub target_y: &'a str,
    pub target_z: &'a str,
    pub fov: &'a str,
    pub clip_mode: &'a str,
    pub clip_auto: &'a str,
    pub clip_manual: &'a str,
    pub near: &'a str,
    pub far: &'a str,
    pub reset_camera: &'a str,
    pub clip_clamp_near_warning: &'a str,
    pub clip_clamp_far_warning: &'a str,
    pub unit_deg: &'a str,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CameraInspectorPart {
    PresetFront,
    PresetBack,
    PresetLeft,
    PresetRight,
    PresetTop,
    PresetBottom,
    ProjectionPerspective,
    ProjectionOrthographic,
    UpAxisY,
    UpAxisZ,
    YawDec,
    YawTrack,
    YawInc,
    PitchDec,
    PitchTrack,
    PitchInc,
    DistanceDec,
    DistanceTrack,
    DistanceInc,
    TargetXDec,
    TargetXTrack,
    TargetXInc,
    TargetYDec,
    TargetYTrack,
    TargetYInc,
    TargetZDec,
    TargetZTrack,
    TargetZInc,
    FovDec,
    FovTrack,
    FovInc,
    ClipModeAuto,
    ClipModeManual,
    ClipNearDec,
    ClipNearTrack,
    ClipNearInc,
    ClipFarDec,
    ClipFarTrack,
    ClipFarInc,
    ResetCamera,
}

impl CameraInspectorPart {
    pub const PRESETS: [(Self, ViewPreset); 6] = [
        (Self::PresetFront, ViewPreset::Front),
        (Self::PresetBack, ViewPreset::Back),
        (Self::PresetLeft, ViewPreset::Left),
        (Self::PresetRight, ViewPreset::Right),
        (Self::PresetTop, ViewPreset::Top),
        (Self::PresetBottom, ViewPreset::Bottom),
    ];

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

    #[must_use]
    pub const fn hit_node(self, base: u64) -> u64 {
        base.wrapping_add(self.sub_id_offset())
    }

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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraInspectorParamRowLayout {
    pub row_rect: Rect,
    pub dec_rect: Rect,
    pub track_rect: Rect,
    pub inc_rect: Rect,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraInspectorLayout {
    pub panel_rect: Rect,
    pub header_rect: Rect,
    pub preset_rects: [Rect; 6],
    pub projection_rects: [Rect; 2],
    pub up_axis_rects: [Rect; 2],
    pub clip_header_rect: Rect,
    pub clip_mode_rects: [Rect; 2],
    pub param_rows: [CameraInspectorParamRowLayout; 9],
    pub reset_button_rect: Rect,
    pub clip_warning_rect: Rect,
}

impl CameraInspectorLayout {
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

    let half_w = ((inner_w - ITEM_GAP) * 0.5).max(24.0);
    let projection_rects = [
        Rect::new(inner_x, y, half_w, BUTTON_HEIGHT),
        Rect::new(inner_x + half_w + ITEM_GAP, y, half_w, BUTTON_HEIGHT),
    ];
    y += BUTTON_HEIGHT + SECTION_GAP;

    let up_axis_rects = [
        Rect::new(inner_x, y, half_w, BUTTON_HEIGHT),
        Rect::new(inner_x + half_w + ITEM_GAP, y, half_w, BUTTON_HEIGHT),
    ];
    y += BUTTON_HEIGHT + SECTION_GAP;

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

#[derive(Debug, Clone, PartialEq)]
pub struct Viewport3DCameraInspectorDesc<'a> {
    pub camera: OrbitCamera,
    pub labels: Viewport3DCameraInspectorLabels<'a>,
    pub hovered_part: Option<CameraInspectorPart>,
    pub active_part: Option<CameraInspectorPart>,
    pub interactive: bool,
    pub width: f32,
    pub target_range: f32,
    pub alt: &'a str,
    pub z: u16,
    pub clip_warning: Option<&'a str>,
    pub clip_clamp_info: Option<ClipPlaneClampInfo>,
}

impl Default for Viewport3DCameraInspectorDesc<'static> {
    fn default() -> Self {
        Self::new(OrbitCamera::default())
    }
}

impl<'a> Viewport3DCameraInspectorDesc<'a> {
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

    #[must_use]
    pub const fn with_labels(mut self, labels: Viewport3DCameraInspectorLabels<'a>) -> Self {
        self.labels = labels;
        self
    }

    #[must_use]
    pub const fn with_hovered_part(mut self, part: Option<CameraInspectorPart>) -> Self {
        self.hovered_part = part;
        self
    }

    #[must_use]
    pub const fn with_active_part(mut self, part: Option<CameraInspectorPart>) -> Self {
        self.active_part = part;
        self
    }

    #[must_use]
    pub const fn with_interactive(mut self, interactive: bool) -> Self {
        self.interactive = interactive;
        self
    }

    #[must_use]
    pub fn with_width(mut self, width: f32) -> Self {
        self.width = if width.is_finite() && width > 0.0 {
            width
        } else {
            CAMERA_INSPECTOR_DEFAULT_WIDTH
        };
        self
    }

    #[must_use]
    pub fn with_target_range(mut self, range: f32) -> Self {
        self.target_range = if range.is_finite() && range > 0.0 {
            range
        } else {
            CAMERA_INSPECTOR_DEFAULT_TARGET_RANGE
        };
        self
    }

    #[must_use]
    pub const fn with_alt(mut self, alt: &'a str) -> Self {
        self.alt = alt;
        self
    }

    #[must_use]
    pub const fn with_z(mut self, z: u16) -> Self {
        self.z = z;
        self
    }

    #[must_use]
    pub const fn with_clip_warning(mut self, warning: Option<&'a str>) -> Self {
        self.clip_warning = warning;
        self
    }

    #[must_use]
    pub const fn with_clip_clamp_info(mut self, info: Option<ClipPlaneClampInfo>) -> Self {
        self.clip_clamp_info = info;
        self
    }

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ClipPlaneClampReason {
    None,
    NearClampedBelowFar,
    FarClampedAboveNear,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipPlaneClampInfo {
    pub near: f32,
    pub far: f32,
    pub reason: ClipPlaneClampReason,
}

impl ClipPlaneClampInfo {
    #[must_use]
    pub const fn was_clamped(self) -> bool {
        !matches!(self.reason, ClipPlaneClampReason::None)
    }
}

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

#[must_use]
pub fn emit_viewport_3d_camera_inspector(
    node: u64,
    rect: Rect,
    desc: &Viewport3DCameraInspectorDesc<'_>,
    state: ControlState,
) -> WidgetOutput {
    emit_viewport_3d_camera_inspector_with_shaper(node, rect, desc, state, |_, _, _| Vec::new())
}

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

    let active_interactive = desc.interactive && !state.disabled;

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
