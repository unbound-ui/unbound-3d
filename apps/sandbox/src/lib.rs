pub mod i18n;
pub mod lookdev_r2;
pub mod lookdev_r5;
pub mod scenes;
pub mod settings;
pub mod title_bar;
pub mod updater;

use std::cell::Cell;
use std::rc::Rc;

use crate::i18n::{ActiveNoticeState, NoticeDescriptor, SandboxStrings};
use crate::lookdev_r2::LookDevR2Settings;
use crate::scenes::{
    GeometryPreset, MIXED_LOOKDEV_PBR_LAYER, MIXED_LOOKDEV_TOON_CLOTH_LAYER,
    MIXED_LOOKDEV_TOON_FACE_LAYER, NavPresetConfirmModel, TEX_MATCAP,
    apply_mixed_style_lookdev_scene, build_preset_scene, has_custom_nav_params,
    switch_nav_preset_preserving_custom, upload_showcase_textures,
};
use crate::settings::{
    CARD_SETTINGS_VP_AA_MODE, CARD_SETTINGS_VP_AABB, CARD_SETTINGS_VP_DEBUG_INSPECTOR,
    CARD_SETTINGS_VP_GRID, CARD_SETTINGS_VP_MIXED_LOOKDEV, CARD_SETTINGS_VP_NAV_PRESET,
    CARD_SETTINGS_VP_QUALITY, CARD_SETTINGS_VP_R2_GTAO, CARD_SETTINGS_VP_R2_HEIGHT_FOG,
    CARD_SETTINGS_VP_R2_MOTION_VECTORS, CARD_SETTINGS_VP_R2_REFRACTION, CARD_SETTINGS_VP_SHADOWS,
    CARD_SETTINGS_VP_TURNTABLE, CARD_SETTINGS_VP_UP_AXIS, ShowcaseSettings,
    Viewport3DSettingsHooks, Viewport3DSettingsSnapshot, resolve_theme_kind,
    settings_card_control_key,
};
use crate::title_bar::{
    NODE_GLOBAL_UPDATE_BANNER, NODE_TITLE_BAR_OVERLAY, TitleBarAction, TitleBarRenderParams,
    UPDATE_BANNER_HEIGHT, emit_showcase_title_bar, emit_showcase_update_banner,
    hit_test_global_update_banner,
};
use crate::updater::{
    ShowcaseUpdater, UpdateActionKind, UpdateActionOutcome, UpdateUiPhase, UpdateUiProjection,
    open_external_url,
};
use unbound_3d_core::{
    CullMode, DebugShadingMode, FrameVertexUpdate, FrontFace, LightingConfig, OrbitCamera,
    RenderLayerMask, RenderQualityTier, UpAxis,
};
use unbound_3d_host::Viewport3DHostController;
use unbound_3d_ui::{
    CameraInspectorPart, ClipPlaneClampInfo, DebugLayerToggle, EscapeOutcome,
    LightDirectionPad3DDesc, LightDirectionPadPart, OrientationGizmo3DDesc,
    Viewport3DCameraInspectorDesc, Viewport3DController, Viewport3DDebugInspectorPanel,
    Viewport3DDesc, Viewport3DDisplaySettings, Viewport3DEvent, Viewport3DNavigationPreset,
    Viewport3DNodeBindings, Viewport3DScaleBarDesc, Viewport3DState, Viewport3DStateHostExt,
    Viewport3DStatsData, Viewport3DStatsOverlayDesc, camera_inspector_drag_event,
    camera_inspector_event_for_hit, emit_light_direction_pad_3d_with_shaper,
    emit_orientation_gizmo_3d, emit_viewport_3d_camera_inspector_with_shaper,
    emit_viewport_3d_debug_panel_with_shaper, emit_viewport_3d_scale_bar_with_shaper,
    emit_viewport_3d_stats_overlay_with_shaper, light_pad_event_for_interaction,
    light_pad_event_for_part, mount_custom_3d_widget, mount_viewport_3d_with_overlay,
    shading_mode_uses_shadows, shading_select_event, translate_viewport_shortcut_with_state,
};
use unbound_app::Edges;
use unbound_app::prelude::{
    Align, AlignX, AlignY, AppContext, AppEvent, AppKey, Application, ButtonDesc, ButtonVariant,
    Dim, DirtyFlags, EventOutcome, FloatingSurfaceDesc, Justify, PointerButton, RawNodeDesc, Rect,
    ScrollViewConfig, TextCtx, TextStyle, ThemeKind, Token, Vec2, ViewBuilder,
};
use unbound_gpu::ViewportId;
use unbound_settings::SettingsViewBuilderExt;
use unbound_text::GlyphQuad;
use unbound_updater_ui::{BridgeEventOutcome, BridgeHostAction};
use unbound_widgets::{FluentIcon, TITLE_BAR_HEIGHT, UpdateBannerAction, segmented_slot_node};

pub const SHOWCASE_VIEWPORT_ID: ViewportId = ViewportId::new(1);

pub const NODE_VIEWPORT: u64 = 10_000;

pub const NODE_GIZMO: u64 = 11_000;

pub const NODE_TOOLBAR: u64 = 12_000;

pub const NODE_STATS: u64 = 13_000;

pub const NODE_SCALE_BAR: u64 = 14_000;

pub const NODE_DEBUG_INSPECTOR_PANEL: u64 = 16_000;

pub const NODE_CAMERA_INSPECTOR: u64 = 21_000;

pub const NODE_LIGHT_PAD: u64 = 22_000;

const NODE_WINDOW_SHELL: u64 = 900;
const NODE_SETTINGS_ROOT: u64 = 51_000;
const NODE_ROOT: u64 = 1_000;
const NODE_STAGE: u64 = 1_100;
const NODE_SIDEBAR: u64 = 2_000;
const NODE_SIDEBAR_SCROLL: u64 = 2_001;
const NODE_SIDEBAR_BODY: u64 = 2_002;
const NODE_TITLE: u64 = 2_010;
const NODE_DIAG_LINE_1: u64 = 2_011;
const NODE_DIAG_LINE_2: u64 = 2_012;
const NODE_PRESET_ROW: u64 = 2_020;
const NODE_SHADING_ROW: u64 = 2_030;
const NODE_QUALITY_ROW: u64 = 2_040;
const NODE_SHADOWS_HINT: u64 = 2_041;
const NODE_RASTER_ROW: u64 = 2_050;
const NODE_AXIS_NAV_ROW: u64 = 2_060;
const NODE_NAV_CUSTOM_ROW: u64 = 2_061;
const NODE_NAV_ADV_ROW: u64 = 2_062;
const NODE_ANIM_ROW: u64 = 2_070;
const NODE_UPDATE_STATUS: u64 = 2_080;
const NODE_UPDATE_ROW: u64 = 2_081;
const NODE_MAT_ACTIONS_ROW: u64 = 2_090;

const BTN_PRESET_TORUS: u64 = 3_001;
const BTN_PRESET_SPHERE: u64 = 3_002;
const BTN_PRESET_CUBE: u64 = 3_003;
const BTN_PRESET_LOOKDEV: u64 = 3_004;
const BTN_PRESET_MIXED_LOOKDEV: u64 = 3_005;
const BTN_PRESET_LOOKDEV_R2: u64 = 3_006;
const BTN_SHADING_PREV: u64 = 3_010;
const BTN_SHADING_NEXT: u64 = 3_011;
const BTN_QUALITY_PREVIEW: u64 = 3_020;
const BTN_QUALITY_STUDIO: u64 = 3_021;
const BTN_QUALITY_ULTRA: u64 = 3_022;
const BTN_TOGGLE_SHADOWS: u64 = 3_030;
const BTN_CYCLE_CULL: u64 = 3_031;
const BTN_TOGGLE_FRONT_FACE: u64 = 3_032;
const BTN_TOGGLE_UP_AXIS: u64 = 3_040;
const BTN_NAV_STANDARD: u64 = 3_041;
const BTN_NAV_BLENDER: u64 = 3_042;
const BTN_NAV_MAYA: u64 = 3_043;
const BTN_NAV_RESTORE_DEFAULTS: u64 = 3_044;
const BTN_NAV_INVERT_Y: u64 = 3_045;
const BTN_NAV_INERTIA: u64 = 3_046;
const BTN_NAV_DRS: u64 = 3_047;
const BTN_TOGGLE_ANIM: u64 = 3_050;
const BTN_TOGGLE_TURNTABLE: u64 = 3_051;
const BTN_TOGGLE_MATCAP: u64 = 3_052;
const BTN_UPDATE_PRIMARY: u64 = 3_060;
const BTN_UPDATE_SECONDARY: u64 = 3_061;
const BTN_UPDATE_CANCEL: u64 = 3_062;
const BTN_RESET_LIGHTING: u64 = 3_070;
const BTN_RESET_MATERIAL: u64 = 3_071;
const BTN_CLEAR_ROUGHNESS: u64 = 3_072;
const BTN_CLEAR_METALLIC: u64 = 3_073;
const BTN_RESET_CAMERA: u64 = 3_074;

const NODE_TOP_BAR: u64 = 4_000;
const BTN_TOP_SHADING_TRIGGER: u64 = 4_001;
const NODE_TOP_SHADING_POPUP: u64 = 4_002;
const BTN_SHADING_DIRECT_BASE: u64 = 4_010;
const BTN_TOP_PRESET_TORUS: u64 = 4_031;
const BTN_TOP_PRESET_SPHERE: u64 = 4_032;
const BTN_TOP_PRESET_CUBE: u64 = 4_033;
const BTN_TOP_PRESET_LOOKDEV: u64 = 4_034;
const BTN_TOP_PRESET_MIXED_LOOKDEV: u64 = 4_035;
const BTN_TOP_PRESET_LOOKDEV_R2: u64 = 4_036;
const BTN_TOP_UNDO: u64 = 4_040;
const BTN_TOP_REDO: u64 = 4_041;
const BTN_TOP_INSPECTOR_TOGGLE: u64 = 4_042;
const BTN_TOP_SHORTCUT_HELP: u64 = 4_043;
const BTN_TOP_RESET_CAM: u64 = 4_044;
const NODE_TOP_SCOPE_BADGE: u64 = 4_045;
const BTN_TOP_DEBUG_INSPECTOR: u64 = 4_046;
const BTN_TOP_SCENE_PICKER: u64 = 4_047;
const NODE_TOP_SCENE_POPUP: u64 = 4_048;
const NODE_INSP_CARD_DIAG: u64 = 4_500;
const NODE_INSP_CARD_SCENES: u64 = 4_510;
const NODE_INSP_CARD_RENDER: u64 = 4_520;
const NODE_INSP_CARD_NAV: u64 = 4_530;
const NODE_INSP_CARD_UPDATES: u64 = 4_540;

const NODE_DRAWER_SCRIM: u64 = 4_100;
const NODE_INSPECTOR_TABS: u64 = 4_101;
const BTN_TAB_CAMERA: u64 = 4_110;
const BTN_TAB_LIGHT: u64 = 4_111;
const BTN_TAB_SCENE: u64 = 4_112;
const BTN_INSPECTOR_CLOSE: u64 = 4_113;

const NODE_NOTICE_SURFACE: u64 = 4_200;
const NODE_NOTICE_TEXT: u64 = 4_201;
const BTN_NOTICE_PRIMARY: u64 = 4_202;
const BTN_NOTICE_SECONDARY: u64 = 4_203;

const NODE_SHORTCUT_SCRIM: u64 = 4_300;
const NODE_SHORTCUT_MODAL: u64 = 4_301;
const BTN_SHORTCUT_CLOSE: u64 = 4_302;
const NODE_SHORTCUT_TITLE: u64 = 4_303;
const NODE_SHORTCUT_BODY_0: u64 = 4_310;

const NODE_NAV_CONFIRM_SCRIM: u64 = 4_400;
const NODE_NAV_CONFIRM_MODAL: u64 = 4_401;
const NODE_NAV_CONFIRM_TITLE: u64 = 4_402;
const NODE_NAV_CONFIRM_BODY: u64 = 4_403;
const BTN_NAV_CONFIRM_OK: u64 = 4_404;
const BTN_NAV_CONFIRM_CANCEL: u64 = 4_405;

const SIDEBAR_WIDTH: f32 = 316.0;
const NARROW_BREAKPOINT_PX: f32 = 920.0;
const SAFE_MARGIN_PX: f32 = 12.0;
const TOP_BAR_Y_PX: f32 = 12.0;
const SHADING_POPUP_Y_PX: f32 = 54.0;
const INSPECTOR_TOP_Y_PX: f32 = 56.0;
const DEBUG_PANEL_Y_PX: f32 = 60.0;
const NOTICE_BOTTOM_Y_OFFSET_PX: f32 = 64.0;
const MAX_WINDOW_DIM_PX: f32 = 16_384.0;
const MAX_ANIM_DT_SECS: f32 = 0.1;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewportChromeLayout {
    pub top_chrome_y: f32,
    pub top_bar_y: f32,
    pub popup_y: f32,
    pub inspector_top_y: f32,
    pub debug_panel_y: f32,
    pub right_avoidance_px: f32,
}

#[must_use]
pub fn compute_viewport_chrome_layout(
    banner_visible: bool,
    inspector_open: bool,
    is_narrow: bool,
) -> ViewportChromeLayout {
    let banner_height = if banner_visible {
        UPDATE_BANNER_HEIGHT
    } else {
        0.0
    };
    let top_chrome_y = TITLE_BAR_HEIGHT + banner_height;
    let right_avoidance_px = if inspector_open && !is_narrow {
        SIDEBAR_WIDTH + SAFE_MARGIN_PX
    } else {
        0.0
    };
    ViewportChromeLayout {
        top_chrome_y,
        top_bar_y: top_chrome_y + TOP_BAR_Y_PX,
        popup_y: top_chrome_y + SHADING_POPUP_Y_PX,
        inspector_top_y: top_chrome_y + INSPECTOR_TOP_Y_PX,
        debug_panel_y: top_chrome_y + DEBUG_PANEL_Y_PX,
        right_avoidance_px,
    }
}

impl ViewportChromeLayout {
    #[must_use]
    pub fn gizmo_host_rect(self, viewport_rect: Rect) -> Rect {
        let width = (viewport_rect.size.x - self.right_avoidance_px).max(120.0);
        let height = (viewport_rect.size.y - self.top_chrome_y).max(120.0);
        Rect::new(
            viewport_rect.origin.x,
            viewport_rect.origin.y + self.top_chrome_y,
            width,
            height,
        )
    }

    #[must_use]
    pub fn scale_bar_host_rect(self, viewport_rect: Rect) -> Rect {
        let width = (viewport_rect.size.x - self.right_avoidance_px).max(120.0);
        let height = (viewport_rect.size.y - self.top_chrome_y).max(120.0);
        Rect::new(
            viewport_rect.origin.x,
            viewport_rect.origin.y + self.top_chrome_y,
            width,
            height,
        )
    }

    #[must_use]
    pub fn inspector_island_rect(self, window_size: Vec2) -> Rect {
        let island_x = (window_size.x - SIDEBAR_WIDTH - SAFE_MARGIN_PX).max(SAFE_MARGIN_PX);
        let island_y = self.inspector_top_y;
        let island_h = (window_size.y - island_y - SAFE_MARGIN_PX).max(240.0);
        Rect::new(island_x, island_y, SIDEBAR_WIDTH, island_h)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveView {
    Viewport,

    Settings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InspectorTab {
    Camera,

    LightingMaterial,

    SceneUpdates,
}

#[inline]
fn is_finite_vec2(pos: Vec2) -> bool {
    pos.x.is_finite() && pos.y.is_finite()
}

#[inline]
fn sanitize_window_size(size: Vec2) -> Option<Vec2> {
    if !is_finite_vec2(size) || size.x < 1.0 || size.y < 1.0 {
        return None;
    }
    Some(Vec2::new(
        size.x.clamp(1.0, MAX_WINDOW_DIM_PX),
        size.y.clamp(1.0, MAX_WINDOW_DIM_PX),
    ))
}

fn compute_ground_elevation(min: [f32; 3], max: [f32; 3], up_axis: UpAxis) -> f32 {
    if !min.iter().all(|v| v.is_finite()) || !max.iter().all(|v| v.is_finite()) {
        return 0.0;
    }
    let dx = f64::from(max[0]) - f64::from(min[0]);
    let dy = f64::from(max[1]) - f64::from(min[1]);
    let dz = f64::from(max[2]) - f64::from(min[2]);
    let bounds_radius = 0.5 * (dx * dx + dy * dy + dz * dz).sqrt();
    let offset = (bounds_radius * 0.02).max(1e-6);
    let base = match up_axis {
        UpAxis::YUp => f64::from(min[1].min(max[1])),
        UpAxis::ZUp => f64::from(min[2].min(max[2])),
    };
    let elev = (base - offset) as f32;
    if elev.is_finite() { elev } else { 0.0 }
}

pub struct ShowcaseState {
    pub active_view: ActiveView,

    pub settings: ShowcaseSettings,

    pub viewport: Viewport3DState,

    pub controller: Viewport3DController,

    pub preset: GeometryPreset,

    pub base_positions: Vec<[f32; 3]>,

    pub base_normals: Vec<[f32; 3]>,

    pub vertex_count: u32,

    pub triangle_count: u32,

    pub quality_tier: RenderQualityTier,

    pub shadows_enabled: bool,

    pub cull_mode: CullMode,

    pub front_face: FrontFace,

    pub animate_vertices: bool,

    pub anim_phase: f32,

    pub custom_matcap_enabled: bool,

    pub inspector_open: bool,

    pub inspector_tab: InspectorTab,

    pub shading_picker_open: bool,

    pub scene_picker_open: bool,

    pub shortcut_help_open: bool,

    pub active_notice: ActiveNoticeState,

    pub nav_confirm: NavPresetConfirmModel,

    pub clip_clamp_info: Option<ClipPlaneClampInfo>,

    pub text_input_paused: bool,

    pub last_window_size: Vec2,

    pub last_viewport_rect: Rc<Cell<Rect>>,

    pub last_camera_inspector_rect: Rc<Cell<Rect>>,

    pub last_light_pad_rect: Rc<Cell<Rect>>,

    active_inspector_drag: Option<CameraInspectorPart>,

    active_light_pad_drag: Option<LightDirectionPadPart>,

    pub update_ui: UpdateUiProjection,

    last_update_ui_locale: unbound_i18n::Locale,

    pub debug_inspector_open: bool,

    pub debug_inspector_panel: Viewport3DDebugInspectorPanel,

    pub lookdev_r2: LookDevR2Settings,
}

impl ShowcaseState {
    #[must_use]
    pub fn is_idle(&self) -> bool {
        !self.animate_vertices && !self.viewport.is_animating()
    }

    #[must_use]
    pub fn is_narrow(&self) -> bool {
        self.last_window_size.x < NARROW_BREAKPOINT_PX
    }

    #[must_use]
    pub fn effective_shadow_resolution(&self) -> u32 {
        if !self.shadows_enabled {
            0
        } else {
            self.quality_tier.shadow_settings().resolution
        }
    }

    #[must_use]
    pub fn viewport_settings_snapshot(&self, _host_shadow_res: u32) -> Viewport3DSettingsSnapshot {
        let shadow_resolution = self.effective_shadow_resolution();
        Viewport3DSettingsSnapshot {
            quality_tier: self.quality_tier,
            shadows_enabled: self.shadows_enabled,
            shadow_resolution,
            show_grid: self.viewport.display.show_grid,
            show_aabb: self.viewport.display.show_aabb,
            up_axis: self.viewport.up_axis(),
            nav_preset: self.viewport.navigation.preset,
            turntable_enabled: self.viewport.turntable_enabled,
            show_debug_inspector: self.debug_inspector_open,
            mixed_style_lookdev: self.preset == GeometryPreset::MixedStyleLookDev,
            lookdev_r2: self.lookdev_r2,
        }
    }

    #[must_use]
    pub fn has_dismissible_overlay(&self) -> bool {
        self.shortcut_help_open
            || self.nav_confirm.is_open()
            || self.shading_picker_open
            || self.scene_picker_open
            || (self.is_narrow() && self.inspector_open)
    }

    pub fn dismiss_top_overlay(&mut self) -> bool {
        if self.shortcut_help_open {
            self.shortcut_help_open = false;
            return true;
        }
        if self.nav_confirm.is_open() {
            self.nav_confirm.cancel();
            return true;
        }
        if self.shading_picker_open {
            self.shading_picker_open = false;
            return true;
        }
        if self.scene_picker_open {
            self.scene_picker_open = false;
            return true;
        }
        if self.is_narrow() && self.inspector_open {
            self.inspector_open = false;
            return true;
        }
        false
    }

    fn shading_label(&self) -> &'static str {
        SandboxStrings::for_locale(self.settings.locale())
            .shading_mode_label(self.viewport.shading_mode)
    }

    pub fn load_preset(&mut self, preset: GeometryPreset, host: &Viewport3DHostController) {
        self.preset = preset;
        let mesh = build_preset_scene(preset);
        self.base_positions = mesh.vertices.iter().map(|v| v.position).collect();
        self.base_normals = mesh.vertices.iter().map(|v| v.normal).collect();
        self.vertex_count = u32::try_from(mesh.vertices.len()).unwrap_or(u32::MAX);
        self.triangle_count = u32::try_from(mesh.indices.len() / 3).unwrap_or(u32::MAX);
        if let Some(bounds) = mesh.bounds {
            self.viewport.set_bounds(Some((bounds.min, bounds.max)));
            self.viewport.display.ground_elevation =
                compute_ground_elevation(bounds.min, bounds.max, self.viewport.up_axis());
        }
        self.anim_phase = 0.0;
        if preset == GeometryPreset::MixedStyleLookDev {
            let lookdev_cam = OrbitCamera {
                target: [0.0, 0.28, 0.0],
                distance: 4.8,
                orbit_yaw: 0.14,
                orbit_pitch: 0.12,
                ..OrbitCamera::default()
            };
            self.viewport.camera = lookdev_cam;
            self.viewport.default_camera = lookdev_cam;
            if let Err(err) = apply_mixed_style_lookdev_scene(host) {
                eprintln!("unbound-3d-sandbox: apply_mixed_style_lookdev_scene failed: {err}");
                host.set_mesh(mesh);
            }
            self.debug_inspector_open = true;
            self.debug_inspector_panel.sync_from_host(host);
        } else {
            host.clear_instances();
            host.clear_pool_meshes();
            let _ = host.set_pass_inspection(None);
            host.set_debug_layer_visibility_mask(RenderLayerMask::ALL);
            if host.active_strategy_name() != "default_pbr" {
                host.reset_default_render_strategy();
            }
            host.set_mesh(mesh);
            self.debug_inspector_panel.sync_from_host(host);
        }
        self.sync_all_to_host(host);
    }

    pub fn set_up_axis(&mut self, up_axis: UpAxis, host: &Viewport3DHostController) {
        self.viewport.camera.set_up_axis(up_axis);
        self.viewport.default_camera.set_up_axis(up_axis);
        if let Some((min, max)) = self.viewport.bounds {
            self.viewport.display.ground_elevation = compute_ground_elevation(min, max, up_axis);
        }
        self.sync_all_to_host(host);
    }

    fn refresh_clip_clamp_warning(&mut self, near_was: f32, far_was: f32) {
        if !near_was.is_finite() || !far_was.is_finite() {
            return;
        }
        let (near_now, far_now) = self.viewport.camera.effective_clip_planes();
        if !near_now.is_finite() || !far_now.is_finite() {
            return;
        }
        let near_clamped = (near_now - near_was).abs() > 1e-5 && near_was >= far_was;
        let far_clamped = (far_now - far_was).abs() > 1e-5 && far_was <= near_was;
        if near_clamped {
            let (_, info) =
                unbound_3d_ui::make_manual_near_checked(&self.viewport.camera, near_was);
            self.clip_clamp_info = Some(info);
        } else if far_clamped {
            let (_, info) = unbound_3d_ui::make_manual_far_checked(&self.viewport.camera, far_was);
            self.clip_clamp_info = Some(info);
        } else if far_now > near_now {
            self.clip_clamp_info = None;
        }
    }

    pub fn sync_all_to_host(&self, host: &Viewport3DHostController) {
        self.viewport.sync_to_host(host);
        host.set_quality_tier(self.quality_tier);
        host.set_shadows_enabled(self.shadows_enabled);
        host.set_cull_mode(self.cull_mode);
        host.set_front_face(self.front_face);
    }

    fn step_vertex_animation(&mut self, dt: f32, host: &Viewport3DHostController) -> bool {
        let count = self.base_positions.len().min(self.base_normals.len());
        if !self.animate_vertices || !dt.is_finite() || dt <= 0.0 || count == 0 {
            return false;
        }
        let clamped_dt = dt.min(MAX_ANIM_DT_SECS);
        let next_phase = (self.anim_phase + clamped_dt * 1.8).rem_euclid(std::f32::consts::TAU);
        self.anim_phase = if next_phase.is_finite() {
            next_phase
        } else {
            0.0
        };
        let pulse = 1.0 + 0.07 * self.anim_phase.sin();
        let mut animated = Vec::with_capacity(count);
        for (p, n) in self.base_positions[..count]
            .iter()
            .zip(&self.base_normals[..count])
        {
            let wave = 0.035 * (p[1] * 4.0 + self.anim_phase).sin();
            animated.push([
                p[0] * pulse + n[0] * wave,
                p[1] + n[1] * wave,
                p[2] * pulse + n[2] * wave,
            ]);
        }
        host.update_frame_vertices(FrameVertexUpdate::new(animated));
        true
    }
}

pub struct ShowcaseApp {
    host: Viewport3DHostController,
    updater: ShowcaseUpdater,
    persistent_settings: bool,
    preloaded_settings: Option<ShowcaseSettings>,
}

impl Default for ShowcaseApp {
    fn default() -> Self {
        Self::new()
    }
}

impl ShowcaseApp {
    #[must_use]
    pub fn new() -> Self {
        let host = Viewport3DHostController::new(SHOWCASE_VIEWPORT_ID)
            .with_debug_label("unbound-3d-official-showcase");
        Self {
            host,
            updater: ShowcaseUpdater::new_default(),
            persistent_settings: false,
            preloaded_settings: None,
        }
    }

    #[must_use]
    pub fn with_persistent_settings(mut self, enabled: bool) -> Self {
        self.persistent_settings = enabled;
        self
    }

    #[must_use]
    pub fn with_settings(mut self, settings: ShowcaseSettings) -> Self {
        self.preloaded_settings = Some(settings);
        self
    }

    #[must_use]
    pub fn with_startup_auto_check(mut self, enabled: bool) -> Self {
        self.updater = self.updater.with_startup_auto_check(enabled);
        self
    }

    #[must_use]
    pub fn updater_handle(&self) -> ShowcaseUpdater {
        self.updater.clone()
    }

    #[must_use]
    pub const fn host(&self) -> &Viewport3DHostController {
        &self.host
    }

    pub fn set_preset(&self, state: &mut ShowcaseState, preset: GeometryPreset) {
        state.load_preset(preset, &self.host);
    }

    pub fn set_debug_mode(&self, state: &mut ShowcaseState, mode: DebugShadingMode) {
        let _ = state
            .viewport
            .apply_event(&Viewport3DEvent::SetShadingMode(mode));
        state.sync_all_to_host(&self.host);
    }

    pub fn set_quality_tier(&self, state: &mut ShowcaseState, tier: RenderQualityTier) {
        state.quality_tier = tier;
        state.sync_all_to_host(&self.host);
    }

    pub fn set_up_axis(&self, state: &mut ShowcaseState, up_axis: UpAxis) {
        state.set_up_axis(up_axis, &self.host);
    }

    pub fn set_animate_vertices(&self, state: &mut ShowcaseState, enabled: bool) {
        state.animate_vertices = enabled;
    }

    fn cycle_debug_mode(&self, state: &mut ShowcaseState, step: isize) {
        let len = DebugShadingMode::ALL.len() as isize;
        if len == 0 {
            return;
        }
        let current = DebugShadingMode::ALL
            .iter()
            .position(|&m| m == state.viewport.shading_mode)
            .unwrap_or(0) as isize;
        let step_mod = step.rem_euclid(len);
        let next = (current + step_mod).rem_euclid(len) as usize;
        if let Some(&mode) = DebugShadingMode::ALL.get(next) {
            let _ = state.viewport.apply_event(&shading_select_event(mode));
            state.sync_all_to_host(&self.host);
        }
    }

    fn switch_nav_preset(&self, state: &mut ShowcaseState, target: Viewport3DNavigationPreset) {
        let outcome = switch_nav_preset_preserving_custom(state.viewport.navigation, target);
        if outcome.changed_preset {
            state.viewport.push_undo_snapshot(state.viewport.snapshot());
            state.viewport.navigation = outcome.next;
        }
        if let Some(notice) = outcome.notice {
            state.active_notice.show(notice);
        } else {
            state.active_notice.clear_if_source("nav_preset");
        }
    }

    fn handle_title_bar_action(
        &mut self,
        state: &mut ShowcaseState,
        action: TitleBarAction,
        ctx: &mut AppContext,
    ) -> bool {
        match action {
            TitleBarAction::BackToViewport => {
                state.active_view = ActiveView::Viewport;
                true
            }
            TitleBarAction::OpenUpdateSettings => {
                self.updater
                    .sync_to_settings(state.settings.controller_mut().view_state_mut());
                state.settings.navigate_to_updates();
                state.active_view = ActiveView::Settings;
                true
            }
            TitleBarAction::CycleTheme => {
                let _ = state.settings.cycle_theme(ctx);
                true
            }
            TitleBarAction::CycleLocale => {
                let next_locale = state.settings.cycle_locale(ctx);
                state.update_ui = self.updater.ui_projection_for_locale(next_locale);
                state.last_update_ui_locale = next_locale;
                true
            }
            TitleBarAction::ToggleSettings => {
                state.active_view = match state.active_view {
                    ActiveView::Viewport => {
                        self.updater
                            .sync_to_settings(state.settings.controller_mut().view_state_mut());
                        ActiveView::Settings
                    }
                    ActiveView::Settings => ActiveView::Viewport,
                };
                true
            }
        }
    }

    pub fn set_debug_inspector_open(&self, state: &mut ShowcaseState, open: bool) {
        state.debug_inspector_open = open;
        if open {
            state.debug_inspector_panel.sync_from_host(&self.host);
        }
    }

    fn handle_settings_viewport_button(&mut self, state: &mut ShowcaseState, node: u64) -> bool {
        let quality_ctrl = settings_card_control_key(CARD_SETTINGS_VP_QUALITY);
        let up_axis_ctrl = settings_card_control_key(CARD_SETTINGS_VP_UP_AXIS);
        let nav_ctrl = settings_card_control_key(CARD_SETTINGS_VP_NAV_PRESET);
        let aa_ctrl = settings_card_control_key(CARD_SETTINGS_VP_AA_MODE);

        if node == segmented_slot_node(quality_ctrl, 0) {
            state.quality_tier = RenderQualityTier::Preview;
            state.sync_all_to_host(&self.host);
            return true;
        }
        if node == segmented_slot_node(quality_ctrl, 1) {
            state.quality_tier = RenderQualityTier::Studio;
            state.sync_all_to_host(&self.host);
            return true;
        }
        if node == segmented_slot_node(quality_ctrl, 2) {
            state.quality_tier = RenderQualityTier::Ultra;
            state.sync_all_to_host(&self.host);
            return true;
        }
        if node == settings_card_control_key(CARD_SETTINGS_VP_SHADOWS) {
            state.shadows_enabled = !state.shadows_enabled;
            state.sync_all_to_host(&self.host);
            return true;
        }
        if node == settings_card_control_key(CARD_SETTINGS_VP_GRID) {
            let _ = state.viewport.apply_event(&Viewport3DEvent::ToggleGrid);
            state.sync_all_to_host(&self.host);
            return true;
        }
        if node == settings_card_control_key(CARD_SETTINGS_VP_AABB) {
            let _ = state.viewport.apply_event(&Viewport3DEvent::ToggleAabb);
            state.sync_all_to_host(&self.host);
            return true;
        }
        if node == segmented_slot_node(up_axis_ctrl, 0) {
            state.set_up_axis(UpAxis::YUp, &self.host);
            return true;
        }
        if node == segmented_slot_node(up_axis_ctrl, 1) {
            state.set_up_axis(UpAxis::ZUp, &self.host);
            return true;
        }
        if node == segmented_slot_node(nav_ctrl, 0) {
            self.switch_nav_preset(state, Viewport3DNavigationPreset::Standard);
            return true;
        }
        if node == segmented_slot_node(nav_ctrl, 1) {
            self.switch_nav_preset(state, Viewport3DNavigationPreset::Blender);
            return true;
        }
        if node == segmented_slot_node(nav_ctrl, 2) {
            self.switch_nav_preset(state, Viewport3DNavigationPreset::Maya);
            return true;
        }
        if node == settings_card_control_key(CARD_SETTINGS_VP_TURNTABLE) {
            let _ = state
                .viewport
                .apply_event(&Viewport3DEvent::ToggleTurntable);
            return true;
        }
        if node == settings_card_control_key(CARD_SETTINGS_VP_DEBUG_INSPECTOR) {
            state.debug_inspector_open = !state.debug_inspector_open;
            if state.debug_inspector_open {
                state.debug_inspector_panel.sync_from_host(&self.host);
            }
            return true;
        }
        if node == settings_card_control_key(CARD_SETTINGS_VP_MIXED_LOOKDEV) {
            let target = if state.preset == GeometryPreset::MixedStyleLookDev {
                GeometryPreset::TorusKnot
            } else {
                GeometryPreset::MixedStyleLookDev
            };
            state.load_preset(target, &self.host);
            return true;
        }
        if node == settings_card_control_key(CARD_SETTINGS_VP_R2_GTAO) {
            state.lookdev_r2.gtao_enabled = !state.lookdev_r2.gtao_enabled;
            return true;
        }
        if node == settings_card_control_key(CARD_SETTINGS_VP_R2_HEIGHT_FOG) {
            state.lookdev_r2.height_fog_enabled = !state.lookdev_r2.height_fog_enabled;
            return true;
        }
        if node == settings_card_control_key(CARD_SETTINGS_VP_R2_REFRACTION) {
            state.lookdev_r2.refraction_enabled = !state.lookdev_r2.refraction_enabled;
            return true;
        }
        if node == settings_card_control_key(CARD_SETTINGS_VP_R2_MOTION_VECTORS) {
            state.lookdev_r2.motion_vectors_enabled = !state.lookdev_r2.motion_vectors_enabled;
            return true;
        }
        if node == segmented_slot_node(aa_ctrl, 0) {
            state.lookdev_r2.aa_mode = unbound_3d_core::AntiAliasingMode::Off;
            return true;
        }
        if node == segmented_slot_node(aa_ctrl, 1) {
            state.lookdev_r2.aa_mode = unbound_3d_core::AntiAliasingMode::Fxaa;
            return true;
        }
        if node == segmented_slot_node(aa_ctrl, 2) {
            state.lookdev_r2.aa_mode = unbound_3d_core::AntiAliasingMode::Smaa;
            return true;
        }
        false
    }

    fn handle_button_click(&mut self, state: &mut ShowcaseState, node: u64) -> bool {
        let shading_end = BTN_SHADING_DIRECT_BASE + DebugShadingMode::ALL.len() as u64;
        if (BTN_SHADING_DIRECT_BASE..shading_end).contains(&node) {
            let idx = (node - BTN_SHADING_DIRECT_BASE) as usize;
            if let Some(&mode) = DebugShadingMode::ALL.get(idx) {
                let _ = state.viewport.apply_event(&shading_select_event(mode));
                state.shading_picker_open = false;
                state.sync_all_to_host(&self.host);
                return true;
            }
        }

        match node {
            BTN_TOP_SHADING_TRIGGER => {
                state.shading_picker_open = !state.shading_picker_open;
                if state.shading_picker_open {
                    state.scene_picker_open = false;
                }
                true
            }
            BTN_TOP_SCENE_PICKER => {
                state.scene_picker_open = !state.scene_picker_open;
                if state.scene_picker_open {
                    state.shading_picker_open = false;
                }
                true
            }
            BTN_TOP_PRESET_TORUS | BTN_PRESET_TORUS => {
                state.scene_picker_open = false;
                state.load_preset(GeometryPreset::TorusKnot, &self.host);
                true
            }
            BTN_TOP_PRESET_SPHERE | BTN_PRESET_SPHERE => {
                state.scene_picker_open = false;
                state.load_preset(GeometryPreset::UvSphere, &self.host);
                true
            }
            BTN_TOP_PRESET_CUBE | BTN_PRESET_CUBE => {
                state.scene_picker_open = false;
                state.load_preset(GeometryPreset::BeveledCube, &self.host);
                true
            }
            BTN_TOP_PRESET_LOOKDEV | BTN_PRESET_LOOKDEV => {
                state.scene_picker_open = false;
                state.load_preset(GeometryPreset::LookDevR1, &self.host);
                true
            }
            BTN_TOP_PRESET_LOOKDEV_R2 | BTN_PRESET_LOOKDEV_R2 => {
                state.scene_picker_open = false;
                state.load_preset(GeometryPreset::LookDevR2, &self.host);
                true
            }
            BTN_TOP_PRESET_MIXED_LOOKDEV | BTN_PRESET_MIXED_LOOKDEV => {
                state.scene_picker_open = false;
                state.load_preset(GeometryPreset::MixedStyleLookDev, &self.host);
                true
            }
            BTN_TOP_DEBUG_INSPECTOR => {
                state.debug_inspector_open = !state.debug_inspector_open;
                if state.debug_inspector_open {
                    state.debug_inspector_panel.sync_from_host(&self.host);
                }
                true
            }
            BTN_TOP_UNDO => {
                if state.viewport.undo() {
                    state.active_notice.show(NoticeDescriptor::Undone {
                        action_label: String::from(state.shading_label()),
                    });
                    state.sync_all_to_host(&self.host);
                    true
                } else {
                    false
                }
            }
            BTN_TOP_REDO => {
                if state.viewport.redo() {
                    state.active_notice.show(NoticeDescriptor::Redone {
                        action_label: String::from(state.shading_label()),
                    });
                    state.sync_all_to_host(&self.host);
                    true
                } else {
                    false
                }
            }
            BTN_TOP_RESET_CAM | BTN_RESET_CAMERA => {
                let _ = state.viewport.apply_event(&Viewport3DEvent::ResetCamera);
                state.sync_all_to_host(&self.host);
                true
            }
            BTN_TOP_INSPECTOR_TOGGLE => {
                state.inspector_open = !state.inspector_open;
                if state.inspector_open && state.inspector_tab == InspectorTab::Camera {
                    state.viewport.camera_inspector_open = true;
                }
                true
            }
            BTN_INSPECTOR_CLOSE => {
                state.inspector_open = false;
                true
            }
            BTN_TOP_SHORTCUT_HELP => {
                state.shortcut_help_open = !state.shortcut_help_open;
                true
            }
            BTN_SHORTCUT_CLOSE | NODE_SHORTCUT_SCRIM => {
                state.shortcut_help_open = false;
                true
            }
            NODE_DRAWER_SCRIM => {
                state.inspector_open = false;
                true
            }
            BTN_TAB_CAMERA => {
                state.inspector_tab = InspectorTab::Camera;
                state.viewport.camera_inspector_open = true;
                true
            }
            BTN_TAB_LIGHT => {
                state.inspector_tab = InspectorTab::LightingMaterial;
                true
            }
            BTN_TAB_SCENE => {
                state.inspector_tab = InspectorTab::SceneUpdates;
                true
            }
            BTN_SHADING_PREV => {
                self.cycle_debug_mode(state, -1);
                true
            }
            BTN_SHADING_NEXT => {
                self.cycle_debug_mode(state, 1);
                true
            }
            BTN_QUALITY_PREVIEW => {
                state.quality_tier = RenderQualityTier::Preview;
                state.sync_all_to_host(&self.host);
                true
            }
            BTN_QUALITY_STUDIO => {
                state.quality_tier = RenderQualityTier::Studio;
                state.sync_all_to_host(&self.host);
                true
            }
            BTN_QUALITY_ULTRA => {
                state.quality_tier = RenderQualityTier::Ultra;
                state.sync_all_to_host(&self.host);
                true
            }
            BTN_TOGGLE_SHADOWS => {
                if !shading_mode_uses_shadows(state.viewport.shading_mode) {
                    state
                        .active_notice
                        .show(NoticeDescriptor::ShadowsUnlitDisabled);
                    return true;
                }
                state.shadows_enabled = !state.shadows_enabled;
                state.sync_all_to_host(&self.host);
                true
            }
            BTN_CYCLE_CULL => {
                state.cull_mode = match state.cull_mode {
                    CullMode::Back => CullMode::Front,
                    CullMode::Front => CullMode::None,
                    CullMode::None => CullMode::Back,
                };
                state.sync_all_to_host(&self.host);
                true
            }
            BTN_TOGGLE_FRONT_FACE => {
                state.front_face = match state.front_face {
                    FrontFace::CounterClockwise => FrontFace::Clockwise,
                    FrontFace::Clockwise => FrontFace::CounterClockwise,
                };
                state.sync_all_to_host(&self.host);
                true
            }
            BTN_TOGGLE_UP_AXIS => {
                let next = match state.viewport.up_axis() {
                    UpAxis::YUp => UpAxis::ZUp,
                    UpAxis::ZUp => UpAxis::YUp,
                };
                state.set_up_axis(next, &self.host);
                true
            }
            BTN_NAV_STANDARD => {
                self.switch_nav_preset(state, Viewport3DNavigationPreset::Standard);
                true
            }
            BTN_NAV_BLENDER => {
                self.switch_nav_preset(state, Viewport3DNavigationPreset::Blender);
                true
            }
            BTN_NAV_MAYA => {
                self.switch_nav_preset(state, Viewport3DNavigationPreset::Maya);
                true
            }
            BTN_NAV_RESTORE_DEFAULTS => {
                state
                    .nav_confirm
                    .request_restore(state.viewport.navigation.preset);
                true
            }
            BTN_NAV_CONFIRM_OK => {
                if let Some((restored, notice)) = state.nav_confirm.confirm() {
                    state.viewport.push_undo_snapshot(state.viewport.snapshot());
                    state.viewport.navigation = restored;
                    state.active_notice.show(notice);
                    return true;
                }
                false
            }
            BTN_NAV_CONFIRM_CANCEL | NODE_NAV_CONFIRM_SCRIM => {
                state.nav_confirm.cancel();
                true
            }
            BTN_NAV_INVERT_Y => {
                state.viewport.push_undo_snapshot(state.viewport.snapshot());
                state.viewport.navigation.invert_y = !state.viewport.navigation.invert_y;
                true
            }
            BTN_NAV_INERTIA => {
                state.viewport.push_undo_snapshot(state.viewport.snapshot());
                state.viewport.navigation.inertia_enabled =
                    !state.viewport.navigation.inertia_enabled;
                true
            }
            BTN_NAV_DRS => {
                state.viewport.push_undo_snapshot(state.viewport.snapshot());
                state.viewport.navigation.adaptive_resolution.enabled =
                    !state.viewport.navigation.adaptive_resolution.enabled;
                true
            }
            BTN_TOGGLE_ANIM => {
                state.animate_vertices = !state.animate_vertices;
                true
            }
            BTN_TOGGLE_TURNTABLE => {
                let _ = state
                    .viewport
                    .apply_event(&Viewport3DEvent::ToggleTurntable);
                true
            }
            BTN_TOGGLE_MATCAP => {
                state.custom_matcap_enabled = !state.custom_matcap_enabled;
                state.viewport.display.matcap_texture_id =
                    state.custom_matcap_enabled.then_some(TEX_MATCAP);
                state.sync_all_to_host(&self.host);
                true
            }
            BTN_RESET_LIGHTING => {
                let _ = state.viewport.apply_event(&Viewport3DEvent::ResetLighting);
                state.sync_all_to_host(&self.host);
                true
            }
            BTN_RESET_MATERIAL => {
                let _ = state
                    .viewport
                    .apply_event(&Viewport3DEvent::ResetMaterialOverrides);
                state.sync_all_to_host(&self.host);
                true
            }
            BTN_CLEAR_ROUGHNESS => {
                let _ = state
                    .viewport
                    .apply_event(&Viewport3DEvent::ClearRoughnessOverride);
                state.sync_all_to_host(&self.host);
                true
            }
            BTN_CLEAR_METALLIC => {
                let _ = state
                    .viewport
                    .apply_event(&Viewport3DEvent::ClearMetallicOverride);
                state.sync_all_to_host(&self.host);
                true
            }
            BTN_NOTICE_PRIMARY => match state.active_notice.active().cloned() {
                Some(NoticeDescriptor::NavPresetKeptCustom { preset }) => {
                    state.nav_confirm.request_restore(preset);
                    true
                }
                Some(NoticeDescriptor::Undone { .. }) => {
                    if state.viewport.redo() {
                        state.active_notice.clear();
                        state.sync_all_to_host(&self.host);
                    }
                    true
                }
                Some(NoticeDescriptor::Redone { .. }) => {
                    if state.viewport.undo() {
                        state.active_notice.clear();
                        state.sync_all_to_host(&self.host);
                    }
                    true
                }
                Some(NoticeDescriptor::UpdaterRestartDeferred { .. }) => {
                    let _ = self.updater.handle_action(UpdateActionKind::RestartNow);
                    state.active_notice.clear();
                    state.update_ui = self.updater.ui_projection();
                    true
                }
                _ => {
                    state.active_notice.clear();
                    true
                }
            },
            BTN_NOTICE_SECONDARY => match state.active_notice.active().cloned() {
                Some(NoticeDescriptor::NavPresetKeptCustom { .. })
                | Some(NoticeDescriptor::NavPresetRestoredDefaults { .. }) => {
                    if state.viewport.undo() {
                        state.active_notice.clear();
                    }
                    true
                }
                _ => {
                    state.active_notice.clear();
                    true
                }
            },
            _ => false,
        }
    }

    fn build_inspector_content(
        &self,
        state: &ShowcaseState,
        strings: SandboxStrings,
        locale: unbound_i18n::Locale,
        col: &mut ViewBuilder<'_>,
    ) {
        let header_desc = RawNodeDesc::container()
            .row()
            .justify(Justify::SpaceBetween)
            .align(Align::Center)
            .width(Dim::percent(100.0))
            .gap(8.0);
        col.container(NODE_TITLE, header_desc, |hdr| {
            hdr.text_primary(NODE_TITLE + 1, strings.top_bar_inspector, 15.0, 600);
            let close_btn = ButtonDesc::icon_btn("").with_shell_icon(FluentIcon::Close);
            hdr.button(BTN_INSPECTOR_CLOSE, close_btn);
        });

        col.row_wrap(NODE_INSPECTOR_TABS, 4.0, |tabs| {
            tabs.button(
                BTN_TAB_CAMERA,
                ButtonDesc::toggle_button(
                    strings.tab_camera,
                    state.inspector_tab == InspectorTab::Camera,
                ),
            );
            tabs.button(
                BTN_TAB_LIGHT,
                ButtonDesc::toggle_button(
                    strings.tab_lighting_material,
                    state.inspector_tab == InspectorTab::LightingMaterial,
                ),
            );
            tabs.button(
                BTN_TAB_SCENE,
                ButtonDesc::toggle_button(
                    strings.tab_scene_updates,
                    state.inspector_tab == InspectorTab::SceneUpdates,
                ),
            );
        });

        match state.inspector_tab {
            InspectorTab::Camera => {
                col.button(
                    BTN_RESET_CAMERA,
                    ButtonDesc::new(Rect::ZERO, strings.btn_reset_camera)
                        .compact()
                        .with_variant(ButtonVariant::Secondary),
                );
                let cam_snapshot = state.viewport.camera;
                let clip_info = state.clip_clamp_info;
                let cam_labels = strings.camera_inspector_labels();
                let cam_rect_cell = Rc::clone(&state.last_camera_inspector_rect);
                let cam_node_desc = RawNodeDesc::container()
                    .width(Dim::percent(100.0))
                    .height(Dim::px(Viewport3DCameraInspectorDesc::preferred_height()));
                mount_custom_3d_widget(
                    col,
                    NODE_CAMERA_INSPECTOR,
                    cam_node_desc,
                    move |emit_ctx, text_ctx| {
                        cam_rect_cell.set(emit_ctx.rect);
                        let desc = Viewport3DCameraInspectorDesc::new(cam_snapshot)
                            .with_labels(cam_labels)
                            .with_clip_clamp_info(clip_info)
                            .with_z(emit_ctx.z_base);
                        emit_viewport_3d_camera_inspector_with_shaper(
                            emit_ctx.key,
                            emit_ctx.rect,
                            &desc,
                            emit_ctx.state,
                            |text, origin, size| shape_with_text_ctx(text_ctx, text, origin, size),
                        )
                    },
                );
            }
            InspectorTab::LightingMaterial => {
                col.row_wrap(NODE_MAT_ACTIONS_ROW, 6.0, |row| {
                    row.button(
                        BTN_RESET_LIGHTING,
                        ButtonDesc::new(Rect::ZERO, strings.btn_reset_lighting)
                            .compact()
                            .with_variant(ButtonVariant::Secondary),
                    );
                    row.button(
                        BTN_RESET_MATERIAL,
                        ButtonDesc::new(Rect::ZERO, strings.btn_reset_material)
                            .compact()
                            .with_variant(ButtonVariant::Secondary),
                    );
                    if state.viewport.display.roughness_override.is_some() {
                        row.button(
                            BTN_CLEAR_ROUGHNESS,
                            ButtonDesc::new(Rect::ZERO, strings.btn_clear_override)
                                .compact()
                                .with_variant(ButtonVariant::Subtle),
                        );
                    }
                    if state.viewport.display.metallic_override.is_some() {
                        row.button(
                            BTN_CLEAR_METALLIC,
                            ButtonDesc::new(Rect::ZERO, strings.btn_clear_override)
                                .compact()
                                .with_variant(ButtonVariant::Subtle),
                        );
                    }
                });

                let lighting_snapshot = state.viewport.lighting;
                let display_snapshot = state.viewport.display;
                let light_labels = strings.light_direction_pad_labels();
                let pad_height =
                    LightDirectionPad3DDesc::from_lighting(&lighting_snapshot, &display_snapshot)
                        .with_labels(light_labels)
                        .preferred_height();
                let pad_rect_cell = Rc::clone(&state.last_light_pad_rect);
                let pad_node_desc = RawNodeDesc::container()
                    .width(Dim::percent(100.0))
                    .height(Dim::px(pad_height));
                mount_custom_3d_widget(
                    col,
                    NODE_LIGHT_PAD,
                    pad_node_desc,
                    move |emit_ctx, text_ctx| {
                        pad_rect_cell.set(emit_ctx.rect);
                        let desc = LightDirectionPad3DDesc::from_lighting(
                            &lighting_snapshot,
                            &display_snapshot,
                        )
                        .with_labels(light_labels)
                        .with_z(emit_ctx.z_base);
                        emit_light_direction_pad_3d_with_shaper(
                            emit_ctx.key,
                            emit_ctx.rect,
                            &desc,
                            emit_ctx.state,
                            |text, origin, size| shape_with_text_ctx(text_ctx, text, origin, size),
                        )
                    },
                );
            }
            InspectorTab::SceneUpdates => {
                let diag = self.host.diagnostics();
                let card_desc = || {
                    RawNodeDesc::container()
                        .column()
                        .width(Dim::percent(100.0))
                        .gap(6.0)
                        .padding(Edges::all(10.0))
                        .radius(8.0)
                        .fill_token(u32::from(Token::CARD_BG.raw()))
                };

                col.container(NODE_INSP_CARD_DIAG, card_desc(), |card| {
                    card.text_primary(
                        NODE_INSP_CARD_DIAG + 1,
                        strings.inspector_section_diagnostics,
                        12.5,
                        600,
                    );
                    card.text_muted(
                        NODE_DIAG_LINE_1,
                        strings.fmt_diag_line_1(
                            state.shading_label(),
                            state.effective_shadow_resolution(),
                            strings.quality_tier_label(state.quality_tier),
                        ),
                        12.0,
                    );
                    card.text_muted(
                        NODE_DIAG_LINE_2,
                        strings.fmt_diag_line_2(
                            diag.rendered_frames,
                            strings.up_axis_label(state.viewport.up_axis()),
                            diag.last_vram_bytes / 1024,
                        ),
                        12.0,
                    );
                });

                col.container(NODE_INSP_CARD_SCENES, card_desc(), |card| {
                    card.text_primary(
                        NODE_INSP_CARD_SCENES + 1,
                        strings.inspector_section_scenes,
                        12.5,
                        600,
                    );
                    card.row_wrap(NODE_PRESET_ROW, 6.0, |row| {
                        row.button(
                            BTN_PRESET_TORUS,
                            ButtonDesc::toggle_button(
                                GeometryPreset::TorusKnot.label_for_locale(locale),
                                state.preset == GeometryPreset::TorusKnot,
                            )
                            .compact(),
                        );
                        row.button(
                            BTN_PRESET_SPHERE,
                            ButtonDesc::toggle_button(
                                GeometryPreset::UvSphere.label_for_locale(locale),
                                state.preset == GeometryPreset::UvSphere,
                            )
                            .compact(),
                        );
                        row.button(
                            BTN_PRESET_CUBE,
                            ButtonDesc::toggle_button(
                                GeometryPreset::BeveledCube.label_for_locale(locale),
                                state.preset == GeometryPreset::BeveledCube,
                            )
                            .compact(),
                        );
                        row.button(
                            BTN_PRESET_LOOKDEV,
                            ButtonDesc::toggle_button(
                                GeometryPreset::LookDevR1.label_for_locale(locale),
                                state.preset == GeometryPreset::LookDevR1,
                            )
                            .compact(),
                        );
                        row.button(
                            BTN_PRESET_LOOKDEV_R2,
                            ButtonDesc::toggle_button(
                                GeometryPreset::LookDevR2.label_for_locale(locale),
                                state.preset == GeometryPreset::LookDevR2,
                            )
                            .compact(),
                        );
                        row.button(
                            BTN_PRESET_MIXED_LOOKDEV,
                            ButtonDesc::toggle_button(
                                GeometryPreset::MixedStyleLookDev.label_for_locale(locale),
                                state.preset == GeometryPreset::MixedStyleLookDev,
                            )
                            .compact(),
                        );
                    });
                });

                let status_style = TextStyle {
                    font_size: 12.0,
                    weight: 400,
                    ..TextStyle::default()
                };
                let shadows_usable = shading_mode_uses_shadows(state.viewport.shading_mode);
                col.container(NODE_INSP_CARD_RENDER, card_desc(), |card| {
                    card.text_primary(
                        NODE_INSP_CARD_RENDER + 1,
                        strings.inspector_section_rendering,
                        12.5,
                        600,
                    );
                    card.row_wrap(NODE_SHADING_ROW, 6.0, |row| {
                        row.button(
                            BTN_SHADING_PREV,
                            ButtonDesc::new(Rect::ZERO, strings.btn_prev_mode).compact(),
                        );
                        row.button(
                            BTN_SHADING_NEXT,
                            ButtonDesc::new(
                                Rect::ZERO,
                                strings.fmt_btn_next_mode(state.shading_label()),
                            )
                            .compact(),
                        );
                        row.button(
                            BTN_TOGGLE_MATCAP,
                            ButtonDesc::toggle_button(
                                strings.btn_matcap_tex,
                                state.custom_matcap_enabled,
                            )
                            .compact(),
                        );
                    });

                    card.row_wrap(NODE_QUALITY_ROW, 6.0, |row| {
                        row.button(
                            BTN_QUALITY_PREVIEW,
                            ButtonDesc::toggle_button(
                                strings.quality_preview,
                                state.quality_tier == RenderQualityTier::Preview,
                            )
                            .compact(),
                        );
                        row.button(
                            BTN_QUALITY_STUDIO,
                            ButtonDesc::toggle_button(
                                strings.quality_studio,
                                state.quality_tier == RenderQualityTier::Studio,
                            )
                            .compact(),
                        );
                        row.button(
                            BTN_QUALITY_ULTRA,
                            ButtonDesc::toggle_button(
                                strings.quality_ultra,
                                state.quality_tier == RenderQualityTier::Ultra,
                            )
                            .compact(),
                        );
                        let mut shadow_btn = ButtonDesc::toggle_button(
                            strings.btn_shadows,
                            shadows_usable && state.shadows_enabled,
                        )
                        .compact();
                        if !shadows_usable {
                            shadow_btn = shadow_btn.with_variant(ButtonVariant::Subtle);
                        }
                        row.button(BTN_TOGGLE_SHADOWS, shadow_btn);
                    });
                    if !shadows_usable {
                        card.text_muted_wrap(
                            NODE_SHADOWS_HINT,
                            strings.shadows_unlit_disabled_hint,
                            status_style.clone(),
                        );
                    }

                    card.row_wrap(NODE_RASTER_ROW, 6.0, |row| {
                        row.button(
                            BTN_CYCLE_CULL,
                            ButtonDesc::new(
                                Rect::ZERO,
                                strings.fmt_btn_cull_mode(strings.cull_mode_label(state.cull_mode)),
                            )
                            .compact(),
                        );
                        row.button(
                            BTN_TOGGLE_FRONT_FACE,
                            ButtonDesc::new(
                                Rect::ZERO,
                                if state.front_face == FrontFace::CounterClockwise {
                                    strings.btn_front_ccw
                                } else {
                                    strings.btn_front_cw
                                },
                            )
                            .compact(),
                        );
                        row.button(
                            BTN_TOGGLE_UP_AXIS,
                            ButtonDesc::toggle_button(
                                match state.viewport.up_axis() {
                                    UpAxis::YUp => strings.btn_axis_y_up,
                                    UpAxis::ZUp => strings.btn_axis_z_up,
                                },
                                state.viewport.up_axis() == UpAxis::ZUp,
                            )
                            .compact(),
                        );
                    });
                });

                col.container(NODE_INSP_CARD_NAV, card_desc(), |card| {
                    card.text_primary(
                        NODE_INSP_CARD_NAV + 1,
                        strings.inspector_section_navigation,
                        12.5,
                        600,
                    );
                    card.row_wrap(NODE_AXIS_NAV_ROW, 6.0, |row| {
                        let preset = state.viewport.navigation.preset;
                        for (btn_key, target) in [
                            (BTN_NAV_STANDARD, Viewport3DNavigationPreset::Standard),
                            (BTN_NAV_BLENDER, Viewport3DNavigationPreset::Blender),
                            (BTN_NAV_MAYA, Viewport3DNavigationPreset::Maya),
                        ] {
                            row.button(
                                btn_key,
                                ButtonDesc::toggle_button(
                                    strings.nav_preset_label(target),
                                    preset == target,
                                )
                                .compact(),
                            );
                        }
                    });
                    if has_custom_nav_params(&state.viewport.navigation) {
                        card.row_wrap(NODE_NAV_CUSTOM_ROW, 6.0, |row| {
                            row.text_muted(
                                NODE_NAV_CUSTOM_ROW + 1,
                                strings.nav_preset_custom_badge,
                                12.0,
                            );
                            row.button(
                                BTN_NAV_RESTORE_DEFAULTS,
                                ButtonDesc::new(Rect::ZERO, strings.nav_restore_preset_defaults)
                                    .compact()
                                    .with_variant(ButtonVariant::Subtle),
                            );
                        });
                    }

                    card.row_wrap(NODE_NAV_ADV_ROW, 6.0, |row| {
                        row.button(
                            BTN_NAV_INVERT_Y,
                            ButtonDesc::toggle_button(
                                strings.nav_advanced_invert_y,
                                state.viewport.navigation.invert_y,
                            )
                            .compact(),
                        );
                        row.button(
                            BTN_NAV_INERTIA,
                            ButtonDesc::toggle_button(
                                strings.nav_advanced_inertia,
                                state.viewport.navigation.inertia_enabled,
                            )
                            .compact(),
                        );
                        row.button(
                            BTN_NAV_DRS,
                            ButtonDesc::toggle_button(
                                strings.nav_advanced_drs,
                                state.viewport.navigation.adaptive_resolution.enabled,
                            )
                            .compact(),
                        );
                    });

                    card.row_wrap(NODE_ANIM_ROW, 6.0, |row| {
                        row.button(
                            BTN_TOGGLE_ANIM,
                            ButtonDesc::toggle_button(
                                strings.btn_vertex_anim,
                                state.animate_vertices,
                            )
                            .compact(),
                        );
                        row.button(
                            BTN_TOGGLE_TURNTABLE,
                            ButtonDesc::toggle_button(
                                strings.btn_turntable,
                                state.viewport.turntable_enabled,
                            )
                            .compact(),
                        );
                    });
                });

                col.container(NODE_INSP_CARD_UPDATES, card_desc(), |card| {
                    card.text_primary(
                        NODE_INSP_CARD_UPDATES + 1,
                        strings.inspector_section_updates,
                        12.5,
                        600,
                    );
                    if state.update_ui.phase == UpdateUiPhase::Failed {
                        card.text_wrap_colored(
                            NODE_UPDATE_STATUS,
                            state.update_ui.status_line.as_str(),
                            status_style.clone(),
                            Token::ERROR,
                        );
                    } else {
                        card.text_muted_wrap(
                            NODE_UPDATE_STATUS,
                            state.update_ui.status_line.as_str(),
                            status_style,
                        );
                    }
                    card.row_wrap(NODE_UPDATE_ROW, 6.0, |row| {
                        if state.update_ui.phase != UpdateUiPhase::Checking {
                            row.button(
                                BTN_UPDATE_PRIMARY,
                                ButtonDesc::new(Rect::ZERO, state.update_ui.primary_label.as_str())
                                    .compact()
                                    .with_variant(ButtonVariant::Primary),
                            );
                        }
                        if let Some(secondary) = &state.update_ui.secondary_label {
                            row.button(
                                BTN_UPDATE_SECONDARY,
                                ButtonDesc::new(Rect::ZERO, secondary.as_str())
                                    .compact()
                                    .with_variant(ButtonVariant::Secondary),
                            );
                        }
                        if let Some(cancel) = &state.update_ui.cancel_label {
                            row.button(
                                BTN_UPDATE_CANCEL,
                                ButtonDesc::new(Rect::ZERO, cancel.as_str())
                                    .compact()
                                    .with_variant(ButtonVariant::Subtle),
                            );
                        }
                    });
                });
            }
        }
    }
}

fn shape_with_text_ctx(
    text_ctx: &mut TextCtx<'_>,
    text: &str,
    origin: Vec2,
    font_size: f32,
) -> Vec<GlyphQuad> {
    if !is_finite_vec2(origin) || !font_size.is_finite() || font_size <= 0.0 {
        return Vec::new();
    }
    text_ctx.shape_line(
        text,
        Rect::new(origin.x, origin.y, 1024.0, (font_size * 1.6).max(16.0)),
        font_size,
        400,
        AlignX::Left,
        AlignY::Top,
    )
}

impl Application for ShowcaseApp {
    type State = ShowcaseState;

    fn init(&mut self, ctx: &mut AppContext) -> Self::State {
        let host_for_factory = self.host.clone();
        ctx.register_viewport_pass_factory(SHOWCASE_VIEWPORT_ID, move || {
            Box::new(host_for_factory.build_pass())
        });

        upload_showcase_textures(&self.host);

        let mut settings = if let Some(preloaded) = self.preloaded_settings.take() {
            preloaded
        } else if self.persistent_settings {
            ShowcaseSettings::new_persistent()
        } else {
            ShowcaseSettings::new_in_memory()
        };
        settings.apply_to_context(ctx);

        let initial_camera = OrbitCamera {
            orbit_yaw: 0.62,
            orbit_pitch: 0.34,
            distance: 4.3,
            ..OrbitCamera::default()
        };
        let display = Viewport3DDisplaySettings {
            clear_color: [0.025, 0.03, 0.045, 1.0],
            show_grid: true,
            ground_elevation: -1.1,
            show_aabb: true,
            matcap_texture_id: Some(TEX_MATCAP),
            ..Viewport3DDisplaySettings::default()
        };
        let viewport = Viewport3DState::new(SHOWCASE_VIEWPORT_ID)
            .with_camera(initial_camera)
            .with_lighting(LightingConfig::default())
            .with_display(display);

        let bindings = Viewport3DNodeBindings::with_overlay_nodes(
            NODE_VIEWPORT,
            Some(NODE_GIZMO),
            None,
            Some(NODE_STATS),
        );
        let controller = Viewport3DController::with_bindings(SHOWCASE_VIEWPORT_ID, bindings);

        let initial_locale = settings.locale();
        let mut state = ShowcaseState {
            active_view: ActiveView::Viewport,
            settings,
            viewport,
            controller,
            preset: GeometryPreset::TorusKnot,
            base_positions: Vec::new(),
            base_normals: Vec::new(),
            vertex_count: 0,
            triangle_count: 0,
            quality_tier: RenderQualityTier::Studio,
            shadows_enabled: true,
            cull_mode: CullMode::Back,
            front_face: FrontFace::CounterClockwise,
            animate_vertices: false,
            anim_phase: 0.0,
            custom_matcap_enabled: true,

            inspector_open: false,
            inspector_tab: InspectorTab::SceneUpdates,
            shading_picker_open: false,
            scene_picker_open: false,
            shortcut_help_open: false,
            active_notice: ActiveNoticeState::new(),
            nav_confirm: NavPresetConfirmModel::new(),
            clip_clamp_info: None,
            text_input_paused: false,
            last_window_size: Vec2::new(1280.0, 800.0),
            last_viewport_rect: Rc::new(Cell::new(Rect::ZERO)),
            last_camera_inspector_rect: Rc::new(Cell::new(Rect::ZERO)),
            last_light_pad_rect: Rc::new(Cell::new(Rect::ZERO)),
            active_inspector_drag: None,
            active_light_pad_drag: None,
            update_ui: self.updater.ui_projection_for_locale(initial_locale),
            last_update_ui_locale: initial_locale,
            debug_inspector_open: false,
            debug_inspector_panel: Viewport3DDebugInspectorPanel::new().with_layer_toggles(vec![
                DebugLayerToggle::new(
                    MIXED_LOOKDEV_PBR_LAYER.raw().trailing_zeros(),
                    "PBR Colonnade",
                ),
                DebugLayerToggle::new(
                    MIXED_LOOKDEV_TOON_FACE_LAYER.raw().trailing_zeros(),
                    "Toon Face",
                ),
                DebugLayerToggle::new(
                    MIXED_LOOKDEV_TOON_CLOTH_LAYER.raw().trailing_zeros(),
                    "Toon Cloth",
                ),
                DebugLayerToggle::new(3, "Layer 3"),
            ]),
            lookdev_r2: LookDevR2Settings::default(),
        };
        let _ = self.updater.on_startup();
        self.updater
            .sync_to_settings(state.settings.controller_mut().view_state_mut());
        state.update_ui = self.updater.ui_projection_for_locale(initial_locale);
        state.load_preset(GeometryPreset::TorusKnot, &self.host);
        state
    }

    fn on_app_exit(&mut self, state: &mut Self::State, _ctx: &mut AppContext) {
        state.settings.flush();
        let _ = self.updater.on_exit();
    }

    fn reduce(
        &mut self,
        state: &mut Self::State,
        event: AppEvent,
        ctx: &mut AppContext,
    ) -> EventOutcome {
        state.text_input_paused = ctx.is_text_input_active();

        if let AppEvent::Tick { dt } = event {
            let mut changed = if state.active_view == ActiveView::Viewport {
                state
                    .controller
                    .handle_app_event(&event, &mut state.viewport, ctx)
            } else {
                false
            };
            if state.active_view == ActiveView::Viewport
                && state.step_vertex_animation(dt, &self.host)
            {
                changed = true;
            }
            if state.debug_inspector_open
                && self.host.shader_reload_status().pending_compilations > 0
            {
                let events = self.host.poll_shader_hot_reload();
                if !events.is_empty() {
                    state.debug_inspector_panel.sync_from_host(&self.host);
                    changed = true;
                }
            }
            let locale = state.settings.locale();
            let update_ui_changed = self.updater.sync_ui_projection_if_changed(
                &mut state.update_ui,
                &mut state.last_update_ui_locale,
                locale,
            );
            if update_ui_changed {
                self.updater
                    .sync_to_settings(state.settings.controller_mut().view_state_mut());
            }
            if changed {
                state.viewport.sync_to_host(&self.host);
            }
            if update_ui_changed {
                return EventOutcome::new(DirtyFlags::ALL);
            }
            if changed {
                return EventOutcome::new(DirtyFlags::PAINT);
            }
            return EventOutcome::new(DirtyFlags::NONE);
        }

        let mut changed = false;
        let mut host_dirty = false;
        let mut click_consumed = false;

        match &event {
            AppEvent::Resize { size } => {
                if let Some(valid_size) = sanitize_window_size(*size)
                    && ((state.last_window_size.x - valid_size.x).abs() > 0.5
                        || (state.last_window_size.y - valid_size.y).abs() > 0.5)
                {
                    state.last_window_size = valid_size;
                    changed = true;
                }
            }
            AppEvent::PointerDown {
                pos,
                target: Some(hit_node),
                button: PointerButton::Left,
                ..
            } if state.active_view == ActiveView::Viewport && is_finite_vec2(*pos) => {
                if let Some(part) =
                    CameraInspectorPart::from_hit_node(NODE_CAMERA_INSPECTOR, *hit_node)
                    && part.is_slider_track()
                {
                    state.viewport.begin_edit_gesture();
                    let (prev_near, prev_far) = state.viewport.camera.effective_clip_planes();
                    let rect = state.last_camera_inspector_rect.get();
                    if let Some(ev) =
                        camera_inspector_drag_event(part, *pos, rect, &state.viewport.camera)
                        && state.viewport.apply_event(&ev)
                    {
                        state.refresh_clip_clamp_warning(prev_near, prev_far);
                        changed = true;
                        host_dirty = true;
                    }
                    state.active_inspector_drag = Some(part);
                    ctx.request_capture(NODE_CAMERA_INSPECTOR);
                } else if let Some(part) =
                    LightDirectionPadPart::from_hit_node(NODE_LIGHT_PAD, *hit_node)
                {
                    state.viewport.begin_edit_gesture();
                    let pad_desc = LightDirectionPad3DDesc::from_lighting(
                        &state.viewport.lighting,
                        &state.viewport.display,
                    );
                    let rect = state.last_light_pad_rect.get();
                    if let Some(ev) = light_pad_event_for_part(part, *pos, rect, &pad_desc)
                        && state.viewport.apply_event(&ev)
                    {
                        changed = true;
                        host_dirty = true;
                    }
                    state.active_light_pad_drag = Some(part);
                    ctx.request_capture(NODE_LIGHT_PAD);
                }
            }
            AppEvent::PointerMove { pos, .. }
                if state.active_view == ActiveView::Viewport && is_finite_vec2(*pos) =>
            {
                if let Some(part) = state.active_inspector_drag {
                    let (prev_near, prev_far) = state.viewport.camera.effective_clip_planes();
                    let rect = state.last_camera_inspector_rect.get();
                    if let Some(ev) =
                        camera_inspector_drag_event(part, *pos, rect, &state.viewport.camera)
                        && state.viewport.apply_event(&ev)
                    {
                        state.refresh_clip_clamp_warning(prev_near, prev_far);
                        changed = true;
                        host_dirty = true;
                    }
                }
                if let Some(part) = state.active_light_pad_drag {
                    let pad_desc = LightDirectionPad3DDesc::from_lighting(
                        &state.viewport.lighting,
                        &state.viewport.display,
                    );
                    let rect = state.last_light_pad_rect.get();
                    if let Some(ev) = light_pad_event_for_part(part, *pos, rect, &pad_desc)
                        && state.viewport.apply_event(&ev)
                    {
                        changed = true;
                        host_dirty = true;
                    }
                }
            }
            AppEvent::PointerUp {
                button: PointerButton::Left,
                ..
            }
            | AppEvent::PointerCancel { .. } => {
                if state.active_inspector_drag.take().is_some()
                    || state.active_light_pad_drag.take().is_some()
                {
                    let _ = state.viewport.commit_edit_gesture();
                    ctx.release_capture();
                }
            }
            AppEvent::Click { node, pos, .. } if is_finite_vec2(*pos) => {
                if let Some(tb_action) = TitleBarAction::from_node(*node) {
                    click_consumed = true;
                    if self.handle_title_bar_action(state, tb_action, ctx) {
                        changed = true;
                    }
                } else if *node == NODE_GLOBAL_UPDATE_BANNER {
                    click_consumed = true;
                    if let Some(banner_state) = self.updater.global_banner_state() {
                        let banner_rect = Rect::new(
                            0.0,
                            TITLE_BAR_HEIGHT,
                            state.last_window_size.x,
                            UPDATE_BANNER_HEIGHT,
                        );
                        let locale = state.settings.locale();
                        if let Some(action) =
                            hit_test_global_update_banner(banner_rect, &banner_state, locale, *pos)
                        {
                            match action {
                                UpdateBannerAction::Primary => {
                                    if matches!(
                                        self.updater.handle_primary_click(),
                                        UpdateActionOutcome::RequestAppExit(_)
                                    ) {
                                        ctx.exit_app();
                                    }
                                }
                                UpdateBannerAction::Secondary => {
                                    let _ = self.updater.handle_secondary_click();
                                }
                                UpdateBannerAction::Dismiss => {
                                    self.updater.dismiss_banner();
                                }
                            }
                            state.update_ui = self.updater.ui_projection_for_locale(locale);
                            state.last_update_ui_locale = locale;
                            changed = true;
                        }
                    }
                } else if state.active_view == ActiveView::Settings {
                    click_consumed = true;
                    if self.handle_settings_viewport_button(state, *node) {
                        changed = true;
                    } else {
                        let system_dark = ctx.theme() == ThemeKind::Dark;
                        let system_accent = ctx.system_accent();
                        if let Some(decoded) = state
                            .settings
                            .controller_mut()
                            .decode_and_handle_action(*node, ctx, system_dark, system_accent)
                        {
                            let (store, view_state, _) =
                                state.settings.controller_mut().parts_mut();
                            match self
                                .updater
                                .handle_settings_event(&decoded, store, view_state)
                            {
                                BridgeEventOutcome::HostAction(
                                    BridgeHostAction::RequestAppExitAfterHandoff(_),
                                ) => {
                                    ctx.exit_app();
                                }
                                BridgeEventOutcome::HostAction(
                                    BridgeHostAction::OpenExternalUrl(url),
                                ) => {
                                    open_external_url(&url);
                                }
                                _ => {}
                            }
                            state.settings.apply_to_context(ctx);
                            let locale = state.settings.locale();
                            state.update_ui = self.updater.ui_projection_for_locale(locale);
                            state.last_update_ui_locale = locale;
                            changed = true;
                        }
                    }
                } else if *node == BTN_UPDATE_PRIMARY {
                    click_consumed = true;
                    if matches!(
                        self.updater.handle_primary_click(),
                        UpdateActionOutcome::RequestAppExit(_)
                    ) {
                        ctx.exit_app();
                    }
                    let locale = state.settings.locale();
                    state.update_ui = self.updater.ui_projection_for_locale(locale);
                    state.last_update_ui_locale = locale;
                    changed = true;
                } else if *node == BTN_UPDATE_SECONDARY {
                    click_consumed = true;
                    let prev_phase = state.update_ui.phase;
                    let _ = self.updater.handle_secondary_click();
                    let locale = state.settings.locale();
                    state.update_ui = self.updater.ui_projection_for_locale(locale);
                    state.last_update_ui_locale = locale;
                    if prev_phase == UpdateUiPhase::ReadyToRestart
                        && let Some(tag) = self.updater.deferred_restart_version()
                    {
                        state
                            .active_notice
                            .show(NoticeDescriptor::UpdaterRestartDeferred {
                                version_tag: tag.to_string(),
                            });
                    }
                    changed = true;
                } else if *node == BTN_UPDATE_CANCEL {
                    click_consumed = true;
                    if let Some(action) = state.update_ui.cancel_action {
                        let _ = self.updater.handle_action(action);
                        let locale = state.settings.locale();
                        state.update_ui = self.updater.ui_projection_for_locale(locale);
                        state.last_update_ui_locale = locale;
                        changed = true;
                    }
                } else if self.handle_button_click(state, *node)
                    || (state.debug_inspector_open
                        && state
                            .debug_inspector_panel
                            .handle_hit_with_host(NODE_DEBUG_INSPECTOR_PANEL, *node, &self.host)
                            .is_some())
                {
                    click_consumed = true;
                    changed = true;
                } else if let Some(ev) = camera_inspector_event_for_hit(
                    NODE_CAMERA_INSPECTOR,
                    *node,
                    *pos,
                    state.last_camera_inspector_rect.get(),
                    &state.viewport.camera,
                ) {
                    click_consumed = true;
                    let (prev_near, prev_far) = state.viewport.camera.effective_clip_planes();
                    if state.viewport.apply_event(&ev) {
                        state.refresh_clip_clamp_warning(prev_near, prev_far);
                        changed = true;
                        host_dirty = true;
                    }
                } else {
                    let pad_desc = LightDirectionPad3DDesc::from_lighting(
                        &state.viewport.lighting,
                        &state.viewport.display,
                    );
                    if let Some(ev) = light_pad_event_for_interaction(
                        NODE_LIGHT_PAD,
                        *node,
                        *pos,
                        state.last_light_pad_rect.get(),
                        &pad_desc,
                    ) {
                        click_consumed = true;
                        if state.viewport.apply_event(&ev) {
                            changed = true;
                            host_dirty = true;
                        }
                    }
                }
            }
            AppEvent::Key {
                key,
                pressed: true,
                modifiers,
            } => {
                if modifiers.ctrl && !modifiers.alt && *key == AppKey::Character(',') {
                    let _ =
                        self.handle_title_bar_action(state, TitleBarAction::ToggleSettings, ctx);
                    changed = true;
                } else if state.active_view == ActiveView::Settings {
                    if *key == AppKey::Escape {
                        state.active_view = ActiveView::Viewport;
                        changed = true;
                    }
                } else if *key == AppKey::Escape {
                    let has_overlay = state.has_dismissible_overlay();
                    match state.viewport.handle_escape(has_overlay) {
                        EscapeOutcome::RolledBackEdit => {
                            state.active_inspector_drag = None;
                            state.active_light_pad_drag = None;
                            ctx.release_capture();
                            state.active_notice.show(NoticeDescriptor::GestureCancelled);
                            changed = true;
                            host_dirty = true;
                        }
                        EscapeOutcome::DismissOverlay => {
                            if state.dismiss_top_overlay() {
                                changed = true;
                            }
                        }
                        EscapeOutcome::NoOp => {}
                    }
                } else if !state.text_input_paused {
                    if let Some(ev) = translate_viewport_shortcut_with_state(
                        *key,
                        *modifiers,
                        false,
                        state.viewport.shading_mode,
                    ) {
                        if state.viewport.apply_event(&ev) {
                            match ev {
                                Viewport3DEvent::Undo => {
                                    state.active_notice.show(NoticeDescriptor::Undone {
                                        action_label: String::from(state.shading_label()),
                                    });
                                }
                                Viewport3DEvent::Redo => {
                                    state.active_notice.show(NoticeDescriptor::Redone {
                                        action_label: String::from(state.shading_label()),
                                    });
                                }
                                _ => {}
                            }
                            changed = true;
                            host_dirty = true;
                        }
                    } else if !modifiers.ctrl && !modifiers.alt && !modifiers.meta {
                        match key {
                            AppKey::Character(ch) if ch.eq_ignore_ascii_case(&'m') => {
                                self.cycle_debug_mode(state, 1);
                                changed = true;
                            }
                            AppKey::Character(ch) if ch.eq_ignore_ascii_case(&'q') => {
                                let next = match state.quality_tier {
                                    RenderQualityTier::Preview => RenderQualityTier::Studio,
                                    RenderQualityTier::Studio => RenderQualityTier::Ultra,
                                    RenderQualityTier::Ultra => RenderQualityTier::Preview,
                                };
                                self.set_quality_tier(state, next);
                                changed = true;
                            }
                            AppKey::Character(ch) if ch.eq_ignore_ascii_case(&'u') => {
                                let next = match state.viewport.up_axis() {
                                    UpAxis::YUp => UpAxis::ZUp,
                                    UpAxis::ZUp => UpAxis::YUp,
                                };
                                state.set_up_axis(next, &self.host);
                                changed = true;
                            }
                            AppKey::Character(' ') => {
                                state.animate_vertices = !state.animate_vertices;
                                changed = true;
                            }
                            AppKey::Character('?') => {
                                state.shortcut_help_open = !state.shortcut_help_open;
                                changed = true;
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {}
        }

        let non_finite_pointer = matches!(
            &event,
            AppEvent::PointerDown { pos, .. }
                | AppEvent::PointerMove { pos, .. }
                | AppEvent::PointerUp { pos, .. }
                | AppEvent::Click { pos, .. }
                if !is_finite_vec2(*pos)
        );
        if state.active_view == ActiveView::Viewport
            && !matches!(event, AppEvent::Key { .. })
            && !click_consumed
            && !non_finite_pointer
            && state
                .controller
                .handle_app_event(&event, &mut state.viewport, ctx)
        {
            changed = true;
            host_dirty = true;
        }

        if host_dirty {
            state.sync_all_to_host(&self.host);
        }
        if changed {
            EventOutcome::new(DirtyFlags::ALL)
        } else {
            EventOutcome::new(DirtyFlags::NONE)
        }
    }

    fn view(&mut self, state: &Self::State, view: &mut ViewBuilder<'_>) {
        let locale = state.settings.locale();
        let strings = SandboxStrings::for_locale(locale);
        let theme_pref = state.settings.theme_preference();
        let resolved_theme = resolve_theme_kind(theme_pref, view.ctx.theme == ThemeKind::Dark);
        let suppress_global_banner =
            state.active_view == ActiveView::Settings && state.settings.is_on_updates_page();
        let global_banner_state = if !suppress_global_banner {
            self.updater.global_banner_state()
        } else {
            None
        };
        let title_bar_params = TitleBarRenderParams {
            settings_open: state.active_view == ActiveView::Settings,
            theme_preference: theme_pref,
            resolved_theme,
            locale,
            update_badge: self.updater.title_bar_badge_state(),
        };

        let shell_desc = RawNodeDesc::container()
            .column()
            .width(Dim::percent(100.0))
            .height(Dim::percent(100.0))
            .fill(Token::CANVAS_BACKDROP.raw());

        view.container(NODE_WINDOW_SHELL, shell_desc, |shell| {
            if state.active_view == ActiveView::Settings {
                emit_showcase_title_bar(shell, title_bar_params);

                if let Some(banner_state) = global_banner_state {
                    emit_showcase_update_banner(shell, banner_state, locale);
                }

                let settings_config = state
                    .settings
                    .view_config(shell.ctx.theme == ThemeKind::Dark);
                let mut view_state_snapshot = state.settings.controller().view_state().clone();
                let host_shadow_res = self.host.diagnostics().last_shadow_resolution;
                let mut hooks = Viewport3DSettingsHooks {
                    snapshot: state.viewport_settings_snapshot(host_shadow_res),
                    locale,
                };
                let body_desc = RawNodeDesc::container()
                    .flex_grow(1.0)
                    .width(Dim::percent(100.0))
                    .height(Dim::percent(100.0));
                shell.container(NODE_SETTINGS_ROOT - 1, body_desc, |body| {
                    body.settings_system(
                        NODE_SETTINGS_ROOT,
                        &settings_config,
                        state.settings.controller().store(),
                        &mut view_state_snapshot,
                        state.settings.controller().registry(),
                        &mut hooks,
                    );
                });
                return;
            }

            let is_narrow = state.is_narrow();
            let banner_visible = global_banner_state.is_some();
            let chrome =
                compute_viewport_chrome_layout(banner_visible, state.inspector_open, is_narrow);

            let hide_corner_huds = is_narrow && state.inspector_open;
            let effective_stats_collapsed = is_narrow || state.viewport.stats_collapsed;

            let root_desc = RawNodeDesc::container()
                .row()
                .flex_grow(1.0)
                .width(Dim::percent(100.0))
                .height(Dim::percent(100.0))
                .fill(Token::CANVAS_BACKDROP.raw());

            shell.container(NODE_ROOT, root_desc, |ui| {
                let stage_desc = RawNodeDesc::container()
                    .flex_grow(1.0)
                    .width(Dim::percent(100.0))
                    .height(Dim::percent(100.0))
                    .fill(Token::CANVAS_BACKDROP.raw());
                ui.container(NODE_STAGE, stage_desc, |stage_ui| {
                    let vp_desc =
                        Viewport3DDesc::new(SHOWCASE_VIEWPORT_ID).with_alt(strings.viewport_alt);
                    let vp_node_desc = RawNodeDesc::container()
                        .width(Dim::percent(100.0))
                        .height(Dim::percent(100.0));

                    let camera = state.viewport.camera;
                    let stats_labels = strings.stats_overlay_labels();
                    let scale_unit_label = strings.scale_unit_label();
                    let gizmo_alt = strings.a11y_gizmo;
                    let stats_alt = strings.a11y_stats_overlay;
                    let scale_bar_alt = strings.a11y_scale_bar;
                    let bounds_size =
                        state.viewport.bounds.map_or([0.0, 0.0, 0.0], |(min, max)| {
                            let axis = |a: f32, b: f32| {
                                let d = (b - a).abs();
                                if d.is_finite() { d } else { 0.0 }
                            };
                            [
                                axis(min[0], max[0]),
                                axis(min[1], max[1]),
                                axis(min[2], max[2]),
                            ]
                        });
                    let stats_data = Viewport3DStatsData::new()
                        .with_counts(state.vertex_count, state.triangle_count)
                        .with_bounds_size(bounds_size)
                        .with_render_scale(state.viewport.active_render_scale)
                        .with_projection(camera.projection);
                    let vp_rect_cell = Rc::clone(&state.last_viewport_rect);

                    mount_viewport_3d_with_overlay(
                        stage_ui,
                        NODE_VIEWPORT,
                        vp_node_desc,
                        &vp_desc,
                        |ov| {
                            let full_overlay = RawNodeDesc::container()
                                .absolute()
                                .width(Dim::percent(100.0))
                                .height(Dim::percent(100.0));

                            if !hide_corner_huds {
                                mount_custom_3d_widget(
                                    ov,
                                    NODE_GIZMO,
                                    full_overlay,
                                    move |emit_ctx, _| {
                                        vp_rect_cell.set(emit_ctx.rect);
                                        let gizmo_rect = chrome.gizmo_host_rect(emit_ctx.rect);
                                        let desc = OrientationGizmo3DDesc::new(camera)
                                            .with_alt(gizmo_alt)
                                            .with_z(emit_ctx.z_base);
                                        emit_orientation_gizmo_3d(
                                            emit_ctx.key,
                                            gizmo_rect,
                                            &desc,
                                            emit_ctx.state,
                                        )
                                    },
                                );
                            }

                            if !hide_corner_huds {
                                mount_custom_3d_widget(
                                    ov,
                                    NODE_STATS,
                                    full_overlay,
                                    move |emit_ctx, text_ctx| {
                                        let desc = Viewport3DStatsOverlayDesc::new(stats_data)
                                            .with_expanded_override(Some(
                                                !effective_stats_collapsed,
                                            ))
                                            .with_labels(stats_labels)
                                            .with_alt(stats_alt)
                                            .with_z(emit_ctx.z_base);
                                        emit_viewport_3d_stats_overlay_with_shaper(
                                            emit_ctx.key,
                                            emit_ctx.rect,
                                            &desc,
                                            emit_ctx.state,
                                            |text, origin, size| {
                                                shape_with_text_ctx(text_ctx, text, origin, size)
                                            },
                                        )
                                    },
                                );
                            }

                            mount_custom_3d_widget(
                                ov,
                                NODE_SCALE_BAR,
                                full_overlay,
                                move |emit_ctx, text_ctx| {
                                    let scale_host_rect = chrome.scale_bar_host_rect(emit_ctx.rect);
                                    let mut desc = Viewport3DScaleBarDesc::new(camera)
                                        .with_alt(scale_bar_alt)
                                        .with_z(emit_ctx.z_base);
                                    desc.unit_label = scale_unit_label;
                                    emit_viewport_3d_scale_bar_with_shaper(
                                        emit_ctx.key,
                                        scale_host_rect,
                                        &desc,
                                        emit_ctx.state,
                                        |text, origin, size| {
                                            shape_with_text_ctx(text_ctx, text, origin, size)
                                        },
                                    )
                                },
                            );

                            if state.debug_inspector_open {
                                let mut panel_snapshot = state.debug_inspector_panel.clone();
                                panel_snapshot.labels = strings.debug_inspector_labels();
                                let layer_names = [
                                    strings.debug_layer_pbr_colonnade,
                                    strings.debug_layer_toon_face,
                                    strings.debug_layer_toon_cloth,
                                    strings.debug_layer_extra,
                                ];
                                for (idx, toggle) in
                                    panel_snapshot.layer_toggles.iter_mut().enumerate()
                                {
                                    if let Some(name) = layer_names.get(idx) {
                                        toggle.label = String::from(*name);
                                    }
                                }
                                panel_snapshot.sync_from_host(&self.host);
                                let panel_w = unbound_3d_ui::DEBUG_INSPECTOR_DEFAULT_WIDTH;
                                let panel_h = panel_snapshot
                                    .compute_layout(Rect::new(0.0, 0.0, panel_w, 420.0))
                                    .content_height
                                    .clamp(160.0, 520.0);
                                mount_custom_3d_widget(
                                    ov,
                                    NODE_DEBUG_INSPECTOR_PANEL,
                                    full_overlay,
                                    move |emit_ctx, text_ctx| {
                                        let panel_rect = Rect::new(
                                            emit_ctx.rect.origin.x + SAFE_MARGIN_PX,
                                            emit_ctx.rect.origin.y + chrome.debug_panel_y,
                                            panel_w,
                                            panel_h,
                                        );
                                        let mut desc = panel_snapshot.clone();
                                        desc.z = emit_ctx.z_base;
                                        emit_viewport_3d_debug_panel_with_shaper(
                                            emit_ctx.key,
                                            panel_rect,
                                            &desc,
                                            emit_ctx.state,
                                            |text, origin, size| {
                                                shape_with_text_ctx(text_ctx, text, origin, size)
                                            },
                                        )
                                    },
                                );
                            }
                        },
                    );
                });

                let top_bar_x = SAFE_MARGIN_PX;
                let active_scene_label = format!(
                    "{}: {} \u{25be}",
                    strings.top_bar_scene_label,
                    state.preset.label_for_locale(locale)
                );
                let active_shading_label = format!("{} \u{25be}", state.shading_label());
                ui.floating_surface(
                    NODE_TOP_BAR,
                    FloatingSurfaceDesc::compact_toolbar(Vec2::new(top_bar_x, chrome.top_bar_y)),
                    |bar| {
                        bar.button(
                            BTN_TOP_SCENE_PICKER,
                            ButtonDesc::toggle_button(active_scene_label, state.scene_picker_open)
                                .compact(),
                        );
                        bar.button(
                            BTN_TOP_SHADING_TRIGGER,
                            ButtonDesc::toggle_button(
                                active_shading_label,
                                state.shading_picker_open,
                            )
                            .compact(),
                        );
                        bar.button(
                            BTN_TOP_RESET_CAM,
                            ButtonDesc::new(Rect::ZERO, strings.tb_reset_camera)
                                .compact()
                                .with_variant(ButtonVariant::Subtle),
                        );
                        bar.button(
                            BTN_TOP_UNDO,
                            ButtonDesc::new(Rect::ZERO, strings.btn_undo)
                                .compact()
                                .with_variant(if state.viewport.can_undo() {
                                    ButtonVariant::Secondary
                                } else {
                                    ButtonVariant::Subtle
                                }),
                        );
                        bar.button(
                            BTN_TOP_REDO,
                            ButtonDesc::new(Rect::ZERO, strings.btn_redo)
                                .compact()
                                .with_variant(if state.viewport.can_redo() {
                                    ButtonVariant::Secondary
                                } else {
                                    ButtonVariant::Subtle
                                }),
                        );
                        if !is_narrow {
                            bar.button(
                                BTN_TOP_DEBUG_INSPECTOR,
                                ButtonDesc::toggle_button(
                                    strings.top_bar_debug_panel,
                                    state.debug_inspector_open,
                                )
                                .compact(),
                            );
                        }
                        bar.button(
                            BTN_TOP_INSPECTOR_TOGGLE,
                            ButtonDesc::toggle_button(
                                strings.top_bar_inspector,
                                state.inspector_open,
                            )
                            .compact(),
                        );
                        bar.button(
                            BTN_TOP_SHORTCUT_HELP,
                            ButtonDesc::toggle_button("?", state.shortcut_help_open).compact(),
                        );
                        if state.text_input_paused {
                            bar.text_muted(
                                NODE_TOP_SCOPE_BADGE,
                                strings.shortcut_input_paused,
                                12.0,
                            );
                        }
                    },
                );

                if state.scene_picker_open {
                    ui.floating_surface(
                        NODE_TOP_SCENE_POPUP,
                        FloatingSurfaceDesc::column(Vec2::new(top_bar_x, chrome.popup_y)),
                        |pop| {
                            for (btn_key, preset) in [
                                (BTN_TOP_PRESET_TORUS, GeometryPreset::TorusKnot),
                                (BTN_TOP_PRESET_SPHERE, GeometryPreset::UvSphere),
                                (BTN_TOP_PRESET_CUBE, GeometryPreset::BeveledCube),
                                (BTN_TOP_PRESET_LOOKDEV, GeometryPreset::LookDevR1),
                                (BTN_TOP_PRESET_LOOKDEV_R2, GeometryPreset::LookDevR2),
                                (
                                    BTN_TOP_PRESET_MIXED_LOOKDEV,
                                    GeometryPreset::MixedStyleLookDev,
                                ),
                            ] {
                                pop.button(
                                    btn_key,
                                    ButtonDesc::toggle_button(
                                        preset.label_for_locale(locale),
                                        state.preset == preset,
                                    )
                                    .compact(),
                                );
                            }
                        },
                    );
                }

                if state.shading_picker_open {
                    ui.floating_surface(
                        NODE_TOP_SHADING_POPUP,
                        FloatingSurfaceDesc::column(Vec2::new(top_bar_x, chrome.popup_y)),
                        |pop| {
                            for (idx, mode) in DebugShadingMode::ALL.iter().enumerate() {
                                pop.button(
                                    BTN_SHADING_DIRECT_BASE + idx as u64,
                                    ButtonDesc::toggle_button(
                                        strings.shading_mode_label(*mode),
                                        state.viewport.shading_mode == *mode,
                                    )
                                    .compact(),
                                );
                            }
                        },
                    );
                }

                if state.inspector_open {
                    if is_narrow {
                        ui.drawer_right(
                            NODE_DRAWER_SCRIM,
                            NODE_SIDEBAR,
                            SIDEBAR_WIDTH.min((state.last_window_size.x - 16.0).max(240.0)),
                            |drawer| {
                                drawer.scroll_view(
                                    NODE_SIDEBAR_SCROLL,
                                    ScrollViewConfig::vertical(),
                                    |scroll| {
                                        let body_desc = RawNodeDesc::container()
                                            .column()
                                            .width(Dim::percent(100.0))
                                            .gap(8.0);
                                        scroll.container(NODE_SIDEBAR_BODY, body_desc, |col| {
                                            self.build_inspector_content(
                                                state, strings, locale, col,
                                            );
                                        });
                                    },
                                );
                            },
                        );
                    } else {
                        let island_rect = chrome.inspector_island_rect(state.last_window_size);
                        let island_desc = FloatingSurfaceDesc::column(island_rect.origin);
                        ui.floating_surface(NODE_SIDEBAR, island_desc, |island| {
                            let wrap_desc = RawNodeDesc::container()
                                .column()
                                .width(Dim::px(island_rect.size.x))
                                .height(Dim::px(island_rect.size.y));
                            island.container(NODE_SIDEBAR_SCROLL - 1, wrap_desc, |wrap| {
                                wrap.scroll_view(
                                    NODE_SIDEBAR_SCROLL,
                                    ScrollViewConfig::vertical(),
                                    |scroll| {
                                        let body_desc = RawNodeDesc::container()
                                            .column()
                                            .width(Dim::percent(100.0))
                                            .gap(8.0);
                                        scroll.container(NODE_SIDEBAR_BODY, body_desc, |col| {
                                            self.build_inspector_content(
                                                state, strings, locale, col,
                                            );
                                        });
                                    },
                                );
                            });
                        });
                    }
                }

                if let Some(notice) = state.active_notice.render_for_locale(locale) {
                    let notice_y = (state.last_window_size.y - NOTICE_BOTTOM_Y_OFFSET_PX)
                        .max(chrome.top_bar_y);
                    ui.floating_surface(
                        NODE_NOTICE_SURFACE,
                        FloatingSurfaceDesc::row(Vec2::new(SAFE_MARGIN_PX, notice_y)),
                        |bar| {
                            bar.text_primary(NODE_NOTICE_TEXT, notice.message, 12.0, 400);
                            if let Some(primary) = notice.primary_action_label {
                                bar.button(
                                    BTN_NOTICE_PRIMARY,
                                    ButtonDesc::new(Rect::ZERO, primary)
                                        .compact()
                                        .with_variant(ButtonVariant::Primary),
                                );
                            }
                            if let Some(secondary) = notice.secondary_action_label {
                                bar.button(
                                    BTN_NOTICE_SECONDARY,
                                    ButtonDesc::new(Rect::ZERO, secondary)
                                        .compact()
                                        .with_variant(ButtonVariant::Secondary),
                                );
                            }
                        },
                    );
                }

                if state.shortcut_help_open {
                    let modal_w = 380.0;
                    let modal_x = ((state.last_window_size.x - modal_w) * 0.5).max(SAFE_MARGIN_PX);
                    let modal_y = (state.last_window_size.y * 0.16).max(chrome.top_bar_y);
                    ui.floating_surface(
                        NODE_SHORTCUT_MODAL,
                        FloatingSurfaceDesc::column(Vec2::new(modal_x, modal_y)),
                        |m| {
                            let box_desc = RawNodeDesc::container()
                                .column()
                                .width(Dim::px(modal_w))
                                .gap(6.0);
                            m.container(NODE_SHORTCUT_SCRIM, box_desc, |col| {
                                col.text_primary(
                                    NODE_SHORTCUT_TITLE,
                                    strings.shortcut_help_title,
                                    15.0,
                                    600,
                                );
                                let lines = [
                                    strings.shortcut_desc_settings,
                                    strings.shortcut_desc_views,
                                    strings.shortcut_desc_focus,
                                    strings.shortcut_desc_reset,
                                    strings.shortcut_desc_projection,
                                    strings.shortcut_desc_grid_aabb,
                                    strings.shortcut_desc_anim_turntable,
                                    strings.shortcut_desc_shading_step,
                                    strings.shortcut_desc_undo_redo,
                                    strings.shortcut_desc_esc,
                                    strings.shortcut_desc_help,
                                ];
                                for (i, line) in lines.iter().enumerate() {
                                    col.text_muted(NODE_SHORTCUT_BODY_0 + i as u64, *line, 12.0);
                                }
                                col.button(
                                    BTN_SHORTCUT_CLOSE,
                                    ButtonDesc::new(Rect::ZERO, strings.updater_btn_dismiss)
                                        .compact()
                                        .with_variant(ButtonVariant::Secondary),
                                );
                            });
                        },
                    );
                }

                if let Some(target_preset) = state.nav_confirm.pending_preset() {
                    let modal_w = 360.0;
                    let modal_x = ((state.last_window_size.x - modal_w) * 0.5).max(SAFE_MARGIN_PX);
                    let modal_y = (state.last_window_size.y * 0.30).max(chrome.top_bar_y);
                    let body_style = TextStyle {
                        font_size: 12.0,
                        weight: 400,
                        ..TextStyle::default()
                    };
                    ui.floating_surface(
                        NODE_NAV_CONFIRM_MODAL,
                        FloatingSurfaceDesc::column(Vec2::new(modal_x, modal_y)),
                        |m| {
                            let box_desc = RawNodeDesc::container()
                                .column()
                                .width(Dim::px(modal_w))
                                .gap(8.0);
                            m.container(NODE_NAV_CONFIRM_SCRIM, box_desc, |col| {
                                col.text_primary(
                                    NODE_NAV_CONFIRM_TITLE,
                                    strings.nav_confirm_restore_title,
                                    14.0,
                                    600,
                                );
                                col.text_muted_wrap(
                                    NODE_NAV_CONFIRM_BODY,
                                    strings.fmt_nav_confirm_restore_body(
                                        strings.nav_preset_label(target_preset),
                                    ),
                                    body_style,
                                );
                                col.row_wrap(BTN_NAV_CONFIRM_OK - 1, 6.0, |row| {
                                    row.button(
                                        BTN_NAV_CONFIRM_OK,
                                        ButtonDesc::new(Rect::ZERO, strings.btn_confirm)
                                            .compact()
                                            .with_variant(ButtonVariant::Primary),
                                    );
                                    row.button(
                                        BTN_NAV_CONFIRM_CANCEL,
                                        ButtonDesc::new(Rect::ZERO, strings.updater_btn_cancel)
                                            .compact()
                                            .with_variant(ButtonVariant::Secondary),
                                    );
                                });
                            });
                        },
                    );
                }
            });

            let title_overlay_desc = RawNodeDesc::container()
                .absolute()
                .column()
                .width(Dim::percent(100.0));
            shell.container(NODE_TITLE_BAR_OVERLAY, title_overlay_desc, |overlay| {
                emit_showcase_title_bar(overlay, title_bar_params);
                if let Some(banner_state) = global_banner_state {
                    emit_showcase_update_banner(overlay, banner_state, locale);
                }
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use unbound_app::prelude::Modifiers;

    use super::*;

    #[test]
    fn showcase_all_three_presets_have_three_alpha_submeshes_and_valid_bounds() {
        for preset in GeometryPreset::ALL {
            let mesh = build_preset_scene(preset);
            assert!(!mesh.vertices.is_empty());
            assert!(!mesh.indices.is_empty());
            let expected = match preset {
                GeometryPreset::LookDevR1 => 14,
                GeometryPreset::LookDevR2 => 6,
                _ => 3,
            };
            assert_eq!(mesh.submeshes.len(), expected);
            assert_eq!(mesh.materials.len(), expected);
            assert!(mesh.bounds.is_some());
        }
    }

    #[test]
    fn showcase_starts_in_zero_fps_idle_state_and_ticks_only_when_animated() {
        let mut app = ShowcaseApp::new();
        let mut ctx = AppContext::new(Vec2::new(1280.0, 800.0));
        let mut state = app.init(&mut ctx);

        assert!(state.is_idle());
        assert!(!state.inspector_open);
        assert_eq!(state.active_view, ActiveView::Viewport);
        let idle_outcome = app.reduce(&mut state, AppEvent::Tick { dt: 1.0 / 60.0 }, &mut ctx);
        assert_eq!(idle_outcome.dirty, DirtyFlags::NONE);
        assert_eq!(state.anim_phase, 0.0);

        app.set_animate_vertices(&mut state, true);
        assert!(!state.is_idle());
        let active_outcome = app.reduce(&mut state, AppEvent::Tick { dt: 0.1 }, &mut ctx);
        assert_eq!(active_outcome.dirty, DirtyFlags::PAINT);
        assert!(state.anim_phase > 0.0);

        app.set_animate_vertices(&mut state, false);
        assert!(state.is_idle());
        let stopped_outcome = app.reduce(&mut state, AppEvent::Tick { dt: 0.1 }, &mut ctx);
        assert_eq!(stopped_outcome.dirty, DirtyFlags::NONE);
    }

    #[test]
    fn showcase_settings_center_ctrl_comma_and_escape_roundtrip() {
        let mut app = ShowcaseApp::new();
        let mut ctx = AppContext::new(Vec2::new(1280.0, 800.0));
        let mut state = app.init(&mut ctx);
        assert_eq!(state.active_view, ActiveView::Viewport);

        let ctrl = Modifiers {
            ctrl: true,
            ..Modifiers::default()
        };
        let open_outcome = app.reduce(
            &mut state,
            AppEvent::Key {
                key: AppKey::Character(','),
                pressed: true,
                modifiers: ctrl,
            },
            &mut ctx,
        );
        assert_ne!(open_outcome.dirty, DirtyFlags::NONE);
        assert_eq!(state.active_view, ActiveView::Settings);

        let close_outcome = app.reduce(
            &mut state,
            AppEvent::Key {
                key: AppKey::Escape,
                pressed: true,
                modifiers: Modifiers::default(),
            },
            &mut ctx,
        );
        assert_ne!(close_outcome.dirty, DirtyFlags::NONE);
        assert_eq!(state.active_view, ActiveView::Viewport);
    }

    #[test]
    fn showcase_cycles_all_12_debug_modes_and_switches_up_axis_and_presets() {
        let mut app = ShowcaseApp::new();
        let mut ctx = AppContext::new(Vec2::new(1280.0, 800.0));
        let mut state = app.init(&mut ctx);

        let mut visited = Vec::new();
        for _ in 0..DebugShadingMode::ALL.len() {
            visited.push(state.viewport.shading_mode);
            let outcome = app.reduce(
                &mut state,
                AppEvent::Key {
                    key: AppKey::Character('m'),
                    pressed: true,
                    modifiers: Modifiers::default(),
                },
                &mut ctx,
            );
            assert_ne!(outcome.dirty, DirtyFlags::NONE);
        }
        assert_eq!(visited.len(), 12);
        assert_eq!(state.viewport.shading_mode, DebugShadingMode::SolidLit);

        app.set_up_axis(&mut state, UpAxis::ZUp);
        assert_eq!(state.viewport.up_axis(), UpAxis::ZUp);

        app.set_preset(&mut state, GeometryPreset::BeveledCube);
        assert_eq!(state.preset, GeometryPreset::BeveledCube);
        assert!(state.vertex_count > 0);

        assert!(!state.viewport.camera_inspector_open);
        let micro_elev =
            compute_ground_elevation([-0.01, -0.01, -0.01], [0.01, 0.01, 0.01], UpAxis::YUp);
        assert!(micro_elev < -0.01 && micro_elev > -0.012);
    }

    #[test]
    fn showcase_narrow_window_drawer_and_escape_priority() {
        let mut app = ShowcaseApp::new();
        let mut ctx = AppContext::new(Vec2::new(820.0, 720.0));
        let mut state = app.init(&mut ctx);

        let _ = app.reduce(
            &mut state,
            AppEvent::Resize {
                size: Vec2::new(820.0, 720.0),
            },
            &mut ctx,
        );
        assert!(state.is_narrow());

        assert!(app.handle_button_click(&mut state, BTN_TOP_INSPECTOR_TOGGLE));
        assert!(state.inspector_open);
        assert!(app.handle_button_click(&mut state, BTN_TOP_SHADING_TRIGGER));
        assert!(state.shading_picker_open);

        let _ = app.reduce(
            &mut state,
            AppEvent::Key {
                key: AppKey::Escape,
                pressed: true,
                modifiers: Modifiers::default(),
            },
            &mut ctx,
        );
        assert!(!state.shading_picker_open);
        assert!(state.inspector_open);

        let _ = app.reduce(
            &mut state,
            AppEvent::Key {
                key: AppKey::Escape,
                pressed: true,
                modifiers: Modifiers::default(),
            },
            &mut ctx,
        );
        assert!(!state.inspector_open);
    }

    #[test]
    fn showcase_bg06_nav_preset_preserves_custom_and_bg10_shadows_disabled_unlit() {
        let mut app = ShowcaseApp::new();
        let mut ctx = AppContext::new(Vec2::new(1280.0, 800.0));
        let mut state = app.init(&mut ctx);

        state.viewport.navigation.invert_y = true;
        assert!(app.handle_button_click(&mut state, BTN_NAV_BLENDER));
        assert_eq!(
            state.viewport.navigation.preset,
            Viewport3DNavigationPreset::Blender
        );
        assert!(state.viewport.navigation.invert_y);
        assert!(state.active_notice.active().is_some());

        app.set_debug_mode(&mut state, DebugShadingMode::Normals);
        let prev_shadows = state.shadows_enabled;
        assert!(app.handle_button_click(&mut state, BTN_TOGGLE_SHADOWS));
        assert_eq!(state.shadows_enabled, prev_shadows);
        assert_eq!(
            state.active_notice.active(),
            Some(&NoticeDescriptor::ShadowsUnlitDisabled)
        );
    }

    #[test]
    fn showcase_shortcuts_fire_once_without_double_dispatch() {
        let mut app = ShowcaseApp::new();
        let mut ctx = AppContext::new(Vec2::new(1280.0, 800.0));
        let mut state = app.init(&mut ctx);

        let grid_before = state.viewport.display.show_grid;
        let _ = app.reduce(
            &mut state,
            AppEvent::Key {
                key: AppKey::Character('g'),
                pressed: true,
                modifiers: Modifiers::default(),
            },
            &mut ctx,
        );
        assert_eq!(state.viewport.display.show_grid, !grid_before);

        let proj_before = state.viewport.camera.projection;
        let _ = app.reduce(
            &mut state,
            AppEvent::Key {
                key: AppKey::Character('p'),
                pressed: true,
                modifiers: Modifiers::default(),
            },
            &mut ctx,
        );
        assert_ne!(state.viewport.camera.projection, proj_before);

        app.set_debug_mode(&mut state, DebugShadingMode::Normals);
        app.set_debug_mode(&mut state, DebugShadingMode::Wireframe);
        let ctrl = Modifiers {
            ctrl: true,
            ..Modifiers::default()
        };
        let _ = app.reduce(
            &mut state,
            AppEvent::Key {
                key: AppKey::Character('z'),
                pressed: true,
                modifiers: ctrl,
            },
            &mut ctx,
        );
        assert_eq!(state.viewport.shading_mode, DebugShadingMode::Normals);
    }

    #[test]
    fn showcase_rejects_non_finite_and_degenerate_resize_pointer_and_dt_inputs() {
        let mut app = ShowcaseApp::new();
        let mut ctx = AppContext::new(Vec2::new(1280.0, 800.0));
        let mut state = app.init(&mut ctx);
        let original_size = state.last_window_size;

        for bad_size in [
            Vec2::new(0.0, 0.0),
            Vec2::new(-320.0, 720.0),
            Vec2::new(f32::NAN, 800.0),
            Vec2::new(1280.0, f32::INFINITY),
        ] {
            let outcome = app.reduce(&mut state, AppEvent::Resize { size: bad_size }, &mut ctx);
            assert_eq!(outcome.dirty, DirtyFlags::NONE);
            assert_eq!(state.last_window_size, original_size);
        }

        let clamped_outcome = app.reduce(
            &mut state,
            AppEvent::Resize {
                size: Vec2::new(99_999.0, 88_888.0),
            },
            &mut ctx,
        );
        assert_eq!(clamped_outcome.dirty, DirtyFlags::ALL);
        assert_eq!(
            state.last_window_size,
            Vec2::new(MAX_WINDOW_DIM_PX, MAX_WINDOW_DIM_PX)
        );

        let cam_before = state.viewport.camera;
        for ev in [
            AppEvent::PointerDown {
                pos: Vec2::new(f32::NAN, 100.0),
                button: PointerButton::Left,
                click_count: 1,
                target: Some(NODE_VIEWPORT),
            },
            AppEvent::PointerMove {
                pos: Vec2::new(f32::INFINITY, 100.0),
                hovered: Some(NODE_VIEWPORT),
            },
            AppEvent::Click {
                node: NODE_VIEWPORT,
                pos: Vec2::new(100.0, f32::NEG_INFINITY),
                count: 1,
            },
        ] {
            let outcome = app.reduce(&mut state, ev, &mut ctx);
            assert_eq!(outcome.dirty, DirtyFlags::NONE);
        }
        assert_eq!(state.viewport.camera, cam_before);

        app.set_animate_vertices(&mut state, true);
        for invalid_dt in [f32::NAN, f32::INFINITY, -1.0, 0.0] {
            let outcome = app.reduce(&mut state, AppEvent::Tick { dt: invalid_dt }, &mut ctx);
            assert_eq!(outcome.dirty, DirtyFlags::NONE);
            assert_eq!(state.anim_phase, 0.0);
        }
        let wake_outcome = app.reduce(&mut state, AppEvent::Tick { dt: 3600.0 }, &mut ctx);
        assert_eq!(wake_outcome.dirty, DirtyFlags::PAINT);
        assert!(state.anim_phase.is_finite());
        assert!(state.anim_phase > 0.0 && state.anim_phase < std::f32::consts::TAU);
        assert!((state.anim_phase - MAX_ANIM_DT_SECS * 1.8).abs() < 1e-5);
    }

    #[test]
    fn showcase_ground_elevation_and_debug_mode_cycle_resist_overflow_and_nan() {
        assert_eq!(
            compute_ground_elevation([f32::NAN, 0.0, 0.0], [1.0, 1.0, 1.0], UpAxis::YUp),
            0.0
        );
        assert_eq!(
            compute_ground_elevation([0.0, 0.0, 0.0], [f32::INFINITY, 1.0, 1.0], UpAxis::ZUp),
            0.0
        );

        let huge = compute_ground_elevation([-1e20, -1e20, -1e20], [1e20, 1e20, 1e20], UpAxis::YUp);
        assert!(huge.is_finite() && huge < -1e20);

        let mut app = ShowcaseApp::new();
        let mut ctx = AppContext::new(Vec2::new(1280.0, 800.0));
        let mut state = app.init(&mut ctx);
        app.cycle_debug_mode(&mut state, isize::MAX);
        app.cycle_debug_mode(&mut state, isize::MIN);
        assert!(DebugShadingMode::ALL.contains(&state.viewport.shading_mode));
    }

    #[test]
    fn viewport_chrome_layout_avoids_update_banner_and_inspector_collisions() {
        let win = Vec2::new(1280.0, 800.0);
        let full_vp = Rect::new(0.0, 0.0, win.x, win.y);
        let desc = OrientationGizmo3DDesc::new(OrbitCamera::default());

        for banner_visible in [false, true] {
            let banner_bottom = if banner_visible {
                TITLE_BAR_HEIGHT + UPDATE_BANNER_HEIGHT
            } else {
                TITLE_BAR_HEIGHT
            };

            let collapsed = compute_viewport_chrome_layout(banner_visible, false, false);
            assert!((collapsed.top_chrome_y - banner_bottom).abs() < 1e-4);
            assert!(collapsed.top_bar_y >= banner_bottom + TOP_BAR_Y_PX - 1e-4);
            assert!(collapsed.popup_y > collapsed.top_bar_y);
            assert!(collapsed.inspector_top_y > collapsed.top_bar_y);
            assert!(collapsed.debug_panel_y > collapsed.top_bar_y);

            let gizmo_collapsed = desc.gizmo_rect(collapsed.gizmo_host_rect(full_vp));
            assert!(gizmo_collapsed.origin.y >= banner_bottom);

            let expanded = compute_viewport_chrome_layout(banner_visible, true, false);
            let inspector_rect = expanded.inspector_island_rect(win);
            let gizmo_expanded = desc.gizmo_rect(expanded.gizmo_host_rect(full_vp));
            assert!(gizmo_expanded.origin.y >= banner_bottom);
            assert!(
                gizmo_expanded.origin.x + gizmo_expanded.size.x + SAFE_MARGIN_PX
                    <= inspector_rect.origin.x + 1e-4
            );

            let scale_host = expanded.scale_bar_host_rect(full_vp);
            assert!(scale_host.origin.x + scale_host.size.x <= inspector_rect.origin.x + 1e-4);
        }
    }

    #[test]
    fn showcase_disables_duplicate_builtin_toolbar_and_localizes_viewport_a11y() {
        let mut app = ShowcaseApp::new();
        let mut ctx = AppContext::new(Vec2::new(1280.0, 800.0));
        let state = app.init(&mut ctx);
        assert_eq!(state.controller.bindings().toolbar_node, None);
        assert_eq!(state.controller.bindings().gizmo_node, Some(NODE_GIZMO));

        for locale in unbound_i18n::Locale::ALL {
            let s = SandboxStrings::for_locale(locale);
            assert!(!s.a11y_gizmo.is_empty());
            assert!(!s.a11y_stats_overlay.is_empty());
            assert!(!s.a11y_scale_bar.is_empty());
            assert!(!s.title_bar_win_minimize.is_empty());
            assert!(!s.title_bar_win_maximize.is_empty());
            assert!(!s.title_bar_win_restore.is_empty());
            assert!(!s.title_bar_win_close.is_empty());
            if locale != unbound_i18n::Locale::EnUs {
                assert_ne!(s.a11y_gizmo, "3D Orientation Gizmo");
                assert_ne!(s.a11y_stats_overlay, "3D Viewport Statistics");
                assert_ne!(s.a11y_scale_bar, "3D Viewport Scale Bar");
            }
        }
    }

    fn collect_world_texts(rt: &unbound_app::AppRuntime<ShowcaseApp>) -> Vec<String> {
        let world = rt.world();
        let mut out = Vec::new();
        let mut stack = vec![world.root()];
        while let Some(id) = stack.pop() {
            if let Some(text) = world.text(id) {
                out.push(text.to_owned());
            }
            for child in world.children(id) {
                stack.push(child);
            }
        }
        out
    }

    fn click_runtime_widget(rt: &mut unbound_app::AppRuntime<ShowcaseApp>, key: u64) {
        let rect = rt
            .widget_rect(key)
            .unwrap_or_else(|| panic!("expected mounted widget rect for key {key}"));
        assert!(
            rect.size.x > 0.0 && rect.size.y > 0.0,
            "widget rect for key {key} must have positive dimensions, got {rect:?}"
        );
        let center = Vec2::new(
            rect.origin.x + rect.size.x * 0.5,
            rect.origin.y + rect.size.y * 0.5,
        );
        rt.pointer_move(center);
        rt.pointer_down(center, PointerButton::Left);
        rt.pointer_up(center, PointerButton::Left);
        let _ = rt.frame(0.016);
    }

    fn click_segmented_slot(
        rt: &mut unbound_app::AppRuntime<ShowcaseApp>,
        control_key: u64,
        slot: usize,
        total_slots: usize,
    ) {
        let rect = rt
            .widget_rect(control_key)
            .unwrap_or_else(|| panic!("expected mounted segmented control rect for {control_key}"));
        assert!(
            rect.size.x > 0.0 && rect.size.y > 0.0,
            "segmented control rect must have positive dimensions, got {rect:?}"
        );
        let slot_w = rect.size.x / total_slots as f32;
        let click_pos = Vec2::new(
            rect.origin.x + slot_w * (slot as f32 + 0.5),
            rect.origin.y + rect.size.y * 0.5,
        );
        rt.pointer_move(click_pos);
        rt.pointer_down(click_pos, PointerButton::Left);
        rt.pointer_up(click_pos, PointerButton::Left);
        let _ = rt.frame(0.016);
    }

    #[test]
    fn settings_viewport_quality_card_clicks_update_tier_shadow_subtitle_and_inspector() {
        let mut rt = unbound_app::AppRuntime::new(ShowcaseApp::new(), Vec2::new(1280.0, 800.0));
        rt.state_mut().active_view = ActiveView::Settings;
        rt.state_mut()
            .settings
            .controller_mut()
            .view_state_mut()
            .navigate_to(
                unbound_settings::SettingsModuleId::Custom(
                    crate::settings::SETTINGS_MODULE_VIEWPORT_3D.to_owned(),
                ),
                None,
            );
        let _ = rt.frame(0.016);

        let locale = rt.state().settings.locale();
        let strings = SandboxStrings::for_locale(locale);
        let quality_ctrl = settings_card_control_key(CARD_SETTINGS_VP_QUALITY);
        assert!(
            rt.widget_rect(quality_ctrl).is_some(),
            "quality segmented control must mount without key collision"
        );

        assert_eq!(rt.state().quality_tier, RenderQualityTier::Studio);
        assert_eq!(rt.state().effective_shadow_resolution(), 2048);
        let initial_texts = collect_world_texts(&rt);
        assert!(
            initial_texts
                .iter()
                .any(|t| t == &strings.fmt_settings_desc_quality_tier(2048)),
            "initial subtitle must display 2048px"
        );

        click_segmented_slot(&mut rt, quality_ctrl, 0, 3);
        assert_eq!(rt.state().quality_tier, RenderQualityTier::Preview);
        assert_eq!(rt.state().effective_shadow_resolution(), 1024);
        assert_eq!(
            rt.state()
                .viewport_settings_snapshot(2048)
                .shadow_resolution,
            1024,
            "snapshot must not stay stuck on stale host_shadow_res"
        );
        let preview_texts = collect_world_texts(&rt);
        assert!(
            preview_texts
                .iter()
                .any(|t| t == &strings.fmt_settings_desc_quality_tier(1024)),
            "subtitle must immediately update to 1024px after clicking Preview"
        );

        click_segmented_slot(&mut rt, quality_ctrl, 2, 3);
        assert_eq!(rt.state().quality_tier, RenderQualityTier::Ultra);
        assert_eq!(rt.state().effective_shadow_resolution(), 4096);
        assert_eq!(
            rt.state()
                .viewport_settings_snapshot(2048)
                .shadow_resolution,
            4096
        );
        let ultra_texts = collect_world_texts(&rt);
        assert!(
            ultra_texts
                .iter()
                .any(|t| t == &strings.fmt_settings_desc_quality_tier(4096)),
            "subtitle must immediately update to 4096px after clicking Ultra"
        );

        rt.state_mut().active_view = ActiveView::Viewport;
        rt.state_mut().inspector_open = true;
        rt.state_mut().inspector_tab = InspectorTab::SceneUpdates;
        let _ = rt.dispatch(AppEvent::Resize {
            size: Vec2::new(1284.0, 800.0),
        });
        let _ = rt.frame(0.016);
        let expected_diag = strings.fmt_diag_line_1(
            rt.state().shading_label(),
            4096,
            strings.quality_tier_label(RenderQualityTier::Ultra),
        );
        let vp_texts = collect_world_texts(&rt);
        assert!(
            vp_texts.iter().any(|t| t == &expected_diag),
            "viewport inspector must immediately show Ultra / 4096px, expected: {expected_diag}"
        );

        rt.state_mut().active_view = ActiveView::Settings;
        let _ = rt.dispatch(AppEvent::Resize {
            size: Vec2::new(1282.0, 800.0),
        });
        let _ = rt.frame(0.016);
        click_segmented_slot(&mut rt, quality_ctrl, 1, 3);
        assert_eq!(rt.state().quality_tier, RenderQualityTier::Studio);
        assert_eq!(rt.state().effective_shadow_resolution(), 2048);
        let studio_texts = collect_world_texts(&rt);
        assert!(
            studio_texts
                .iter()
                .any(|t| t == &strings.fmt_settings_desc_quality_tier(2048)),
            "subtitle must immediately update to 2048px after clicking Studio"
        );
    }

    #[test]
    fn settings_viewport_all_cards_mount_without_key_collision_and_respond_to_clicks() {
        let mut rt = unbound_app::AppRuntime::new(ShowcaseApp::new(), Vec2::new(1280.0, 800.0));
        rt.state_mut().active_view = ActiveView::Settings;
        rt.state_mut()
            .settings
            .controller_mut()
            .view_state_mut()
            .navigate_to(
                unbound_settings::SettingsModuleId::Custom(
                    crate::settings::SETTINGS_MODULE_VIEWPORT_3D.to_owned(),
                ),
                None,
            );
        let _ = rt.frame(0.016);

        let all_cards = [
            CARD_SETTINGS_VP_QUALITY,
            CARD_SETTINGS_VP_SHADOWS,
            CARD_SETTINGS_VP_MIXED_LOOKDEV,
            CARD_SETTINGS_VP_GRID,
            CARD_SETTINGS_VP_AABB,
            CARD_SETTINGS_VP_UP_AXIS,
            CARD_SETTINGS_VP_DEBUG_INSPECTOR,
            CARD_SETTINGS_VP_NAV_PRESET,
            CARD_SETTINGS_VP_TURNTABLE,
            CARD_SETTINGS_VP_AA_MODE,
            CARD_SETTINGS_VP_R2_GTAO,
            CARD_SETTINGS_VP_R2_HEIGHT_FOG,
            CARD_SETTINGS_VP_R2_REFRACTION,
            CARD_SETTINGS_VP_R2_MOTION_VECTORS,
        ];
        for card_key in all_cards {
            let ctrl_key = settings_card_control_key(card_key);
            assert!(
                rt.widget_rect(ctrl_key).is_some(),
                "viewport settings card {card_key} control key {ctrl_key} must mount without collision"
            );
        }

        let locale = rt.state().settings.locale();
        let strings = SandboxStrings::for_locale(locale);
        assert!(rt.state().shadows_enabled);
        click_runtime_widget(&mut rt, settings_card_control_key(CARD_SETTINGS_VP_SHADOWS));
        assert!(!rt.state().shadows_enabled);
        assert_eq!(rt.state().effective_shadow_resolution(), 0);
        let texts_off = collect_world_texts(&rt);
        assert!(
            texts_off
                .iter()
                .any(|t| t == strings.settings_desc_quality_tier_off),
            "quality subtitle must reflect shadows disabled"
        );

        let up_axis_z = segmented_slot_node(settings_card_control_key(CARD_SETTINGS_VP_UP_AXIS), 1);
        let _ = rt.dispatch(AppEvent::Click {
            node: up_axis_z,
            pos: Vec2::new(100.0, 100.0),
            count: 1,
        });
        assert_eq!(rt.state().viewport.up_axis(), UpAxis::ZUp);

        let aa_off = segmented_slot_node(settings_card_control_key(CARD_SETTINGS_VP_AA_MODE), 0);
        let _ = rt.dispatch(AppEvent::Click {
            node: aa_off,
            pos: Vec2::new(100.0, 100.0),
            count: 1,
        });
        assert_eq!(
            rt.state().lookdev_r2.aa_mode,
            unbound_3d_core::AntiAliasingMode::Off
        );

        let grid_before = rt.state().viewport.display.show_grid;
        let _ = rt.dispatch(AppEvent::Click {
            node: settings_card_control_key(CARD_SETTINGS_VP_GRID),
            pos: Vec2::new(100.0, 100.0),
            count: 1,
        });
        assert_eq!(rt.state().viewport.display.show_grid, !grid_before);
    }
}
