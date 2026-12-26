//! `unbound-3d-sandbox`：官方 3D PBR / IBL / 阴影 / 调试着色 Showcase 应用库。
//!
//! 完整串联 `unbound-3d` 四层架构（`core` -> `render` -> `host` + `ui`）与 `unbound-ui` 桌面壳层：
//! - 顶部原生无边框自定义标题栏（`ViewBuilder::title_bar_custom` + 贴边 46×32 窗口控制按钮、
//!   更新状态徽标、三态明暗主题切换、7 语种切换与设置中心入口）；
//! - 全局非侵入式更新横幅（按 ADR-0121 在设置中心 `Updates` 页自动抑制重复显示）；
//! - 统一声明式设置中心（`unbound-settings` + `SettingsController` + `StandardDesktopCapabilities::minimal()`
//!   + 自定义 `"viewport_3d"` 3D 视口设置模块，`Ctrl+,` / `Esc` 快捷切换）；
//! - 100% 满屏纯色 Solid `0px` 3D 主视口，内嵌 4 个受控 HUD 控件与顶部紧凑浮岛工具条、
//!   右侧默认收起三 Tab 检查器及 `<920px` 窄窗抽屉自动避让；
//! - 严格遵守 0-FPS 休眠契约：绝不在 `view()` 中自增动画状态，静止态 `Tick` 返回 `DirtyFlags::NONE`。

pub mod i18n;
pub mod scenes;
pub mod settings;
pub mod title_bar;
pub mod updater;

use std::cell::Cell;
use std::rc::Rc;

use crate::i18n::{ActiveNoticeState, NoticeDescriptor, SandboxStrings};
use crate::scenes::{
    GeometryPreset, MIXED_LOOKDEV_PBR_LAYER, MIXED_LOOKDEV_TOON_CLOTH_LAYER,
    MIXED_LOOKDEV_TOON_FACE_LAYER, NavPresetConfirmModel, TEX_MATCAP,
    apply_mixed_style_lookdev_scene, build_preset_scene, has_custom_nav_params,
    switch_nav_preset_preserving_custom, upload_showcase_textures,
};
use crate::settings::{
    BTN_SETTINGS_VP_AABB, BTN_SETTINGS_VP_DEBUG_INSPECTOR, BTN_SETTINGS_VP_GRID,
    BTN_SETTINGS_VP_MIXED_LOOKDEV, BTN_SETTINGS_VP_NAV_BLENDER, BTN_SETTINGS_VP_NAV_MAYA,
    BTN_SETTINGS_VP_NAV_STANDARD, BTN_SETTINGS_VP_QUALITY_PREVIEW, BTN_SETTINGS_VP_QUALITY_STUDIO,
    BTN_SETTINGS_VP_QUALITY_ULTRA, BTN_SETTINGS_VP_SHADOWS, BTN_SETTINGS_VP_TURNTABLE,
    BTN_SETTINGS_VP_UP_AXIS, ShowcaseSettings, Viewport3DSettingsHooks, Viewport3DSettingsSnapshot,
    resolve_theme_kind,
};
use crate::title_bar::{
    NODE_GLOBAL_UPDATE_BANNER, TitleBarAction, TitleBarRenderParams, emit_showcase_title_bar,
    emit_showcase_update_banner, hit_test_global_update_banner,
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
    Viewport3DStatsData, Viewport3DStatsOverlayDesc, Viewport3DToolbarDesc,
    camera_inspector_drag_event, camera_inspector_event_for_hit,
    emit_light_direction_pad_3d_with_shaper, emit_orientation_gizmo_3d,
    emit_viewport_3d_camera_inspector_with_shaper, emit_viewport_3d_debug_panel_with_shaper,
    emit_viewport_3d_scale_bar_with_shaper, emit_viewport_3d_stats_overlay_with_shaper,
    emit_viewport_3d_toolbar_with_shaper, light_pad_event_for_interaction,
    light_pad_event_for_part, mount_custom_3d_widget, mount_viewport_3d_with_overlay,
    shading_mode_uses_shadows, shading_select_event, translate_viewport_shortcut_with_state,
};
use unbound_app::prelude::{
    AlignX, AlignY, AppContext, AppEvent, AppKey, Application, ButtonDesc, ButtonVariant, Dim,
    DirtyFlags, EventOutcome, FloatingSurfaceDesc, PointerButton, RawNodeDesc, Rect,
    ScrollViewConfig, TextCtx, TextStyle, ThemeKind, Token, Vec2, ViewBuilder,
};
use unbound_gpu::ViewportId;
use unbound_settings::SettingsViewBuilderExt;
use unbound_text::GlyphQuad;
use unbound_updater_ui::{BridgeEventOutcome, BridgeHostAction};
use unbound_widgets::{TITLE_BAR_HEIGHT, UpdateBannerAction};

/// 官方 3D Showcase 主视口唯一标识。
pub const SHOWCASE_VIEWPORT_ID: ViewportId = ViewportId::new(1);

/// 主视口及内嵌 HUD 控件节点键。
pub const NODE_VIEWPORT: u64 = 10_000;
/// 右上角三维方向球节点键。
pub const NODE_GIZMO: u64 = 11_000;
/// 左上角浮层工具栏节点键。
pub const NODE_TOOLBAR: u64 = 12_000;
/// 左下角统计叠层节点键。
pub const NODE_STATS: u64 = 13_000;
/// 右下角世界比例尺节点键。
pub const NODE_SCALE_BAR: u64 = 14_000;
/// 通用 3D 渲染调试检视面板（`Viewport3DDebugInspectorPanel`）节点键。
pub const NODE_DEBUG_INSPECTOR_PANEL: u64 = 16_000;
/// 侧边栏独立相机检视器节点键。
pub const NODE_CAMERA_INSPECTOR: u64 = 21_000;
/// 侧边栏独立光照方向与 IBL 面板节点键。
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

/// 顶部高频浮岛工具条及弹出选择器节点键。
const NODE_TOP_BAR: u64 = 4_000;
const BTN_TOP_SHADING_TRIGGER: u64 = 4_001;
const NODE_TOP_SHADING_POPUP: u64 = 4_002;
const BTN_SHADING_DIRECT_BASE: u64 = 4_010;
const BTN_TOP_PRESET_TORUS: u64 = 4_031;
const BTN_TOP_PRESET_SPHERE: u64 = 4_032;
const BTN_TOP_PRESET_CUBE: u64 = 4_033;
const BTN_TOP_PRESET_LOOKDEV: u64 = 4_034;
const BTN_TOP_PRESET_MIXED_LOOKDEV: u64 = 4_035;
const BTN_TOP_UNDO: u64 = 4_040;
const BTN_TOP_REDO: u64 = 4_041;
const BTN_TOP_INSPECTOR_TOGGLE: u64 = 4_042;
const BTN_TOP_SHORTCUT_HELP: u64 = 4_043;
const BTN_TOP_RESET_CAM: u64 = 4_044;
const NODE_TOP_SCOPE_BADGE: u64 = 4_045;
const BTN_TOP_DEBUG_INSPECTOR: u64 = 4_046;

/// 右侧三 Tab 浮岛检查器与 `<920px` 窄窗抽屉节点键。
const NODE_DRAWER_SCRIM: u64 = 4_100;
const NODE_INSPECTOR_TABS: u64 = 4_101;
const BTN_TAB_CAMERA: u64 = 4_110;
const BTN_TAB_LIGHT: u64 = 4_111;
const BTN_TAB_SCENE: u64 = 4_112;
const BTN_INSPECTOR_CLOSE: u64 = 4_113;

/// 单通道可重译通知浮层节点键（禁止堆叠 Toast）。
const NODE_NOTICE_SURFACE: u64 = 4_200;
const NODE_NOTICE_TEXT: u64 = 4_201;
const BTN_NOTICE_PRIMARY: u64 = 4_202;
const BTN_NOTICE_SECONDARY: u64 = 4_203;

/// 快捷键帮助浮层节点键。
const NODE_SHORTCUT_SCRIM: u64 = 4_300;
const NODE_SHORTCUT_MODAL: u64 = 4_301;
const BTN_SHORTCUT_CLOSE: u64 = 4_302;
const NODE_SHORTCUT_TITLE: u64 = 4_303;
const NODE_SHORTCUT_BODY_0: u64 = 4_310;

/// 恢复导航预设默认值二次确认浮层节点键。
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
const NOTICE_BOTTOM_Y_OFFSET_PX: f32 = 64.0;
const MAX_WINDOW_DIM_PX: f32 = 16_384.0;
const MAX_ANIM_DT_SECS: f32 = 0.1;

/// 主窗口当前激活的内容视图（3D 主视口或统一设置中心）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveView {
    /// 3D PBR 交互主视口。
    Viewport,
    /// 统一声明式设置中心（含 General / Language / Network / Prompts / Updates / 3D Viewport）。
    Settings,
}

/// 右侧三 Tab 浮岛检查器的页签标识。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InspectorTab {
    /// 相机与视角/裁剪面参数页签。
    Camera,
    /// 光照、环境 IBL、材质覆盖与线框参数页签。
    LightingMaterial,
    /// 场景预设、光栅化、导航预设、动画与自更新页签。
    SceneUpdates,
}

#[inline]
fn is_finite_vec2(pos: Vec2) -> bool {
    pos.x.is_finite() && pos.y.is_finite()
}

/// 校验并夹紧窗口逻辑尺寸，拦截最小化 `(0, 0)`、负值与非有限值。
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

/// 按包围盒包围球半径比例计算地面网格高程偏移（覆盖微米级至超大尺度，拦截非有限值与平方溢出）。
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

/// 官方 3D Showcase 运行时状态（纯 CPU 权威状态，经由 `host-bridge` 同步至 GPU 宿主）。
pub struct ShowcaseState {
    /// 当前激活的主窗口视图（3D 视口或统一设置中心）。
    pub active_view: ActiveView,
    /// 统一声明式设置中心状态与控制器。
    pub settings: ShowcaseSettings,
    /// 3D 视口权威交互状态机（相机、12 种着色模式、光照、显示、Turntable、撤销栈与惯性）。
    pub viewport: Viewport3DState,
    /// 消费通用 `AppEvent` 的 3D 视口事件控制器。
    pub controller: Viewport3DController,
    /// 当前激活的程序化几何体预设。
    pub preset: GeometryPreset,
    /// 当前预设的静止基准顶点位置（供 `AppEvent::Tick` 动画变形参考）。
    pub base_positions: Vec<[f32; 3]>,
    /// 当前预设的静止基准顶点法线。
    pub base_normals: Vec<[f32; 3]>,
    /// 当前网格顶点数（用于 `Viewport3DStatsOverlay` 实时展示）。
    pub vertex_count: u32,
    /// 当前网格三角形数（用于 `Viewport3DStatsOverlay` 实时展示）。
    pub triangle_count: u32,
    /// 当前渲染画质档位。
    pub quality_tier: RenderQualityTier,
    /// 是否启用主光阴影贴图。
    pub shadows_enabled: bool,
    /// 动态面剔除模式。
    pub cull_mode: CullMode,
    /// 动态正面绕序。
    pub front_face: FrontFace,
    /// 是否开启由 `AppEvent::Tick` 驱动的顶点热更新动画（默认关闭以保持 0-FPS 休眠）。
    pub animate_vertices: bool,
    /// 当前顶点动画累计相位（弧度）。
    pub anim_phase: f32,
    /// 是否绑定自定义程序化 `MatCap` 纹理（关闭时回落渲染器内置陶瓷 MatCap）。
    pub custom_matcap_enabled: bool,
    /// 右侧三 Tab 浮岛检查器 / 窄窗抽屉是否展开（方案 C 默认收起保持低噪）。
    pub inspector_open: bool,
    /// 右侧检查器当前激活页签。
    pub inspector_tab: InspectorTab,
    /// 顶部工具条 12 种调试着色模式直选弹层是否展开（BG-05）。
    pub shading_picker_open: bool,
    /// 快捷键帮助浮层是否展开（BG-09）。
    pub shortcut_help_open: bool,
    /// 单通道可实时重译的活跃通知槽位（BG-04 / BG-06 / BG-08）。
    pub active_notice: ActiveNoticeState,
    /// 恢复导航预设默认值二次确认状态模型（BG-06）。
    pub nav_confirm: NavPresetConfirmModel,
    /// 最近一次裁剪面防倒挂夹紧信息（仅用于内联告警，禁双通道重复 Toast，BG-10）。
    pub clip_clamp_info: Option<ClipPlaneClampInfo>,
    /// 当前是否处于文本输入聚焦态（暂停单键视口快捷键，BG-09）。
    pub text_input_paused: bool,
    /// 最近一次窗口逻辑尺寸（用于 `<920px` 窄窗响应式折叠与 R2-1 避让）。
    pub last_window_size: Vec2,
    /// 最近一次布局求解得到的主视口逻辑矩形。
    pub last_viewport_rect: Rc<Cell<Rect>>,
    /// 最近一次布局求解得到的相机检视器逻辑矩形。
    pub last_camera_inspector_rect: Rc<Cell<Rect>>,
    /// 最近一次布局求解得到的光照方向面板逻辑矩形。
    pub last_light_pad_rect: Rc<Cell<Rect>>,
    /// 相机检视器当前拖拽中的滑条部件。
    active_inspector_drag: Option<CameraInspectorPart>,
    /// 光照方向面板当前拖拽中的半球/滑条部件。
    active_light_pad_drag: Option<LightDirectionPadPart>,
    /// 侧边栏更新区最近一次投影快照（用于仅在状态变化时触发重绘）。
    pub update_ui: UpdateUiProjection,
    /// 最近一次同步 `update_ui` 时使用的界面语种（用于静止态 `Tick` 零分配短路）。
    last_update_ui_locale: unbound_i18n::Locale,
    /// 是否显示 `unbound-3d-ui` 通用 3D 渲染调试检视面板（默认关闭，切换至 R3 LookDev 展厅时自动展开）。
    pub debug_inspector_open: bool,
    /// 挂载于独立 3D 展厅的通用 `Viewport3DDebugInspectorPanel` 状态（零重复逻辑）。
    pub debug_inspector_panel: Viewport3DDebugInspectorPanel,
}

impl ShowcaseState {
    /// 返回当前应用是否处于静止态（允许宿主严格 0-FPS 休眠）。
    #[must_use]
    pub fn is_idle(&self) -> bool {
        !self.animate_vertices && !self.viewport.is_animating()
    }

    /// 返回当前窗口是否处于 `<920px` 窄窗紧凑降级态。
    #[must_use]
    pub fn is_narrow(&self) -> bool {
        self.last_window_size.x < NARROW_BREAKPOINT_PX
    }

    /// 返回面向 `"viewport_3d"` 设置模块的只读快照。
    #[must_use]
    pub fn viewport_settings_snapshot(&self) -> Viewport3DSettingsSnapshot {
        Viewport3DSettingsSnapshot {
            quality_tier: self.quality_tier,
            shadows_enabled: self.shadows_enabled,
            show_grid: self.viewport.display.show_grid,
            show_aabb: self.viewport.display.show_aabb,
            up_axis: self.viewport.up_axis(),
            nav_preset: self.viewport.navigation.preset,
            turntable_enabled: self.viewport.turntable_enabled,
            show_debug_inspector: self.debug_inspector_open,
            mixed_style_lookdev: self.preset == GeometryPreset::MixedStyleLookDev,
        }
    }

    /// 返回当前是否存在栈顶瞬态弹出层、帮助弹窗、确认弹窗或窄窗覆盖抽屉。
    #[must_use]
    pub fn has_dismissible_overlay(&self) -> bool {
        self.shortcut_help_open
            || self.nav_confirm.is_open()
            || self.shading_picker_open
            || (self.is_narrow() && self.inspector_open)
    }

    /// 按严格优先顺序关闭最顶层弹出层或窄窗抽屉；返回是否有状态变化。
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

    /// 切换几何体预设、重建多子网格并同步至宿主控制器。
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
            // R3 同屏混搭 LookDev 展厅：切换至 MixedStyleStrategy、上传分层柱廊与卡通角色并展开调试面板。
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
            // 恢复默认单网格 DefaultPbrStrategy，清空多物体池与中间 Pass 检视覆盖。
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

    /// 切换世界坐标系上轴（`YUp` / `ZUp`）并同步地面网格高程至宿主控制器。
    pub fn set_up_axis(&mut self, up_axis: UpAxis, host: &Viewport3DHostController) {
        self.viewport.camera.set_up_axis(up_axis);
        self.viewport.default_camera.set_up_axis(up_axis);
        if let Some((min, max)) = self.viewport.bounds {
            self.viewport.display.ground_elevation = compute_ground_elevation(min, max, up_axis);
        }
        self.sync_all_to_host(host);
    }

    /// 检查当前裁剪面状态并在手动裁剪模式下刷新内联告警（BG-10，禁止双通道重复 Toast）。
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

    /// 将全部权威状态与光栅/画质设置无损同步至宿主控制器。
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

/// 基于 `unbound_app::Application` 的官方 3D Showcase 应用入口。
pub struct ShowcaseApp {
    host: Viewport3DHostController,
    updater: ShowcaseUpdater,
    persistent_settings: bool,
}

impl Default for ShowcaseApp {
    fn default() -> Self {
        Self::new()
    }
}

impl ShowcaseApp {
    /// 创建新的官方 3D Showcase 应用实例（默认内存设置、关闭启动自动检查以保护无头测试）。
    #[must_use]
    pub fn new() -> Self {
        let host = Viewport3DHostController::new(SHOWCASE_VIEWPORT_ID)
            .with_debug_label("unbound-3d-official-showcase");
        Self {
            host,
            updater: ShowcaseUpdater::new_default(),
            persistent_settings: false,
        }
    }

    /// 启用或禁用设置中心文件持久化（窗口化生产入口开启，无头测试保持内存态）。
    #[must_use]
    pub fn with_persistent_settings(mut self, enabled: bool) -> Self {
        self.persistent_settings = enabled;
        self
    }

    /// 启用或禁用窗口启动阶段的自动更新检查（默认关闭以保持无头与单测 0-FPS 休眠）。
    #[must_use]
    pub fn with_startup_auto_check(mut self, enabled: bool) -> Self {
        self.updater = self.updater.with_startup_auto_check(enabled);
        self
    }

    /// 返回自更新控制器克隆句柄（供窗口退出后执行 `on_exit` 延迟交接）。
    #[must_use]
    pub fn updater_handle(&self) -> ShowcaseUpdater {
        self.updater.clone()
    }

    /// 返回底层线程安全宿主控制器句柄（供诊断与测试校验）。
    #[must_use]
    pub const fn host(&self) -> &Viewport3DHostController {
        &self.host
    }

    /// 切换几何体预设并同步至宿主（便于测试与外部命令调用）。
    pub fn set_preset(&self, state: &mut ShowcaseState, preset: GeometryPreset) {
        state.load_preset(preset, &self.host);
    }

    /// 切换调试着色模式并同步至宿主。
    pub fn set_debug_mode(&self, state: &mut ShowcaseState, mode: DebugShadingMode) {
        let _ = state
            .viewport
            .apply_event(&Viewport3DEvent::SetShadingMode(mode));
        state.sync_all_to_host(&self.host);
    }

    /// 切换渲染画质档位并同步至宿主。
    pub fn set_quality_tier(&self, state: &mut ShowcaseState, tier: RenderQualityTier) {
        state.quality_tier = tier;
        state.sync_all_to_host(&self.host);
    }

    /// 切换世界坐标系上轴（`YUp` / `ZUp`）并同步地面网格高程。
    pub fn set_up_axis(&self, state: &mut ShowcaseState, up_axis: UpAxis) {
        state.set_up_axis(up_axis, &self.host);
    }

    /// 切换顶点动画开关（关闭后无其他动画时自动恢复 0-FPS 休眠）。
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

    /// 供集成测试直接开关 `Viewport3DDebugInspectorPanel` 浮岛面板并同步宿主检视列表。
    pub fn set_debug_inspector_open(&self, state: &mut ShowcaseState, open: bool) {
        state.debug_inspector_open = open;
        if open {
            state.debug_inspector_panel.sync_from_host(&self.host);
        }
    }

    fn handle_settings_viewport_button(&mut self, state: &mut ShowcaseState, node: u64) -> bool {
        match node {
            BTN_SETTINGS_VP_QUALITY_PREVIEW => {
                state.quality_tier = RenderQualityTier::Preview;
                state.sync_all_to_host(&self.host);
                true
            }
            BTN_SETTINGS_VP_QUALITY_STUDIO => {
                state.quality_tier = RenderQualityTier::Studio;
                state.sync_all_to_host(&self.host);
                true
            }
            BTN_SETTINGS_VP_QUALITY_ULTRA => {
                state.quality_tier = RenderQualityTier::Ultra;
                state.sync_all_to_host(&self.host);
                true
            }
            BTN_SETTINGS_VP_SHADOWS => {
                state.shadows_enabled = !state.shadows_enabled;
                state.sync_all_to_host(&self.host);
                true
            }
            BTN_SETTINGS_VP_GRID => {
                let _ = state.viewport.apply_event(&Viewport3DEvent::ToggleGrid);
                state.sync_all_to_host(&self.host);
                true
            }
            BTN_SETTINGS_VP_AABB => {
                let _ = state.viewport.apply_event(&Viewport3DEvent::ToggleAabb);
                state.sync_all_to_host(&self.host);
                true
            }
            BTN_SETTINGS_VP_UP_AXIS => {
                let next = match state.viewport.up_axis() {
                    UpAxis::YUp => UpAxis::ZUp,
                    UpAxis::ZUp => UpAxis::YUp,
                };
                state.set_up_axis(next, &self.host);
                true
            }
            BTN_SETTINGS_VP_NAV_STANDARD => {
                self.switch_nav_preset(state, Viewport3DNavigationPreset::Standard);
                true
            }
            BTN_SETTINGS_VP_NAV_BLENDER => {
                self.switch_nav_preset(state, Viewport3DNavigationPreset::Blender);
                true
            }
            BTN_SETTINGS_VP_NAV_MAYA => {
                self.switch_nav_preset(state, Viewport3DNavigationPreset::Maya);
                true
            }
            BTN_SETTINGS_VP_TURNTABLE => {
                let _ = state
                    .viewport
                    .apply_event(&Viewport3DEvent::ToggleTurntable);
                true
            }
            BTN_SETTINGS_VP_DEBUG_INSPECTOR => {
                state.debug_inspector_open = !state.debug_inspector_open;
                if state.debug_inspector_open {
                    state.debug_inspector_panel.sync_from_host(&self.host);
                }
                true
            }
            BTN_SETTINGS_VP_MIXED_LOOKDEV => {
                let target = if state.preset == GeometryPreset::MixedStyleLookDev {
                    GeometryPreset::TorusKnot
                } else {
                    GeometryPreset::MixedStyleLookDev
                };
                state.load_preset(target, &self.host);
                true
            }
            _ => false,
        }
    }

    fn handle_button_click(&mut self, state: &mut ShowcaseState, node: u64) -> bool {
        // 顶部 12 种调试着色模式直选弹层（BG-05）。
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
                true
            }
            BTN_TOP_PRESET_TORUS | BTN_PRESET_TORUS => {
                state.load_preset(GeometryPreset::TorusKnot, &self.host);
                true
            }
            BTN_TOP_PRESET_SPHERE | BTN_PRESET_SPHERE => {
                state.load_preset(GeometryPreset::UvSphere, &self.host);
                true
            }
            BTN_TOP_PRESET_CUBE | BTN_PRESET_CUBE => {
                state.load_preset(GeometryPreset::BeveledCube, &self.host);
                true
            }
            BTN_TOP_PRESET_LOOKDEV | BTN_PRESET_LOOKDEV => {
                state.load_preset(GeometryPreset::LookDevR1, &self.host);
                true
            }
            BTN_TOP_PRESET_MIXED_LOOKDEV | BTN_PRESET_MIXED_LOOKDEV => {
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
                // 非受光着色模式下显式禁用阴影开关并提示原因（BG-10）。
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
        // 检查器标题栏 + 关闭按钮。
        let header_desc = RawNodeDesc::container()
            .row()
            .width(Dim::percent(100.0))
            .gap(6.0);
        col.container(NODE_TITLE, header_desc, |hdr| {
            hdr.text_primary(NODE_TITLE + 1, strings.top_bar_inspector, 14.0, 600);
            let close_btn = ButtonDesc::new(Rect::ZERO, "X")
                .compact()
                .with_variant(ButtonVariant::Subtle);
            hdr.button(BTN_INSPECTOR_CLOSE, close_btn);
        });

        // 三 Tab 切换条：相机 / 光照材质 / 场景与更新。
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
                // 相机重置按钮（BG-02）与独立 Viewport3DCameraInspector（含 BG-10 内联裁剪面告警）。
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
                // 重置默认与清除材质覆盖入口（BG-02）。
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

                // LightDirectionPad3D（已包含主光色块、光强滑块、Azimuth/Elevation 降级滑块与独立子级 A11y）。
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
                // 诊断读数（使用静态标签消除每帧 format!("{:?}") 堆分配）。
                let diag = self.host.diagnostics();
                col.text_muted(
                    NODE_DIAG_LINE_1,
                    strings.fmt_diag_line_1(
                        state.shading_label(),
                        diag.last_shadow_resolution,
                        strings.quality_tier_label(state.quality_tier),
                    ),
                    12.0,
                );
                col.text_muted(
                    NODE_DIAG_LINE_2,
                    strings.fmt_diag_line_2(
                        diag.rendered_frames,
                        strings.up_axis_label(state.viewport.up_axis()),
                        diag.last_vram_bytes / 1024,
                    ),
                    12.0,
                );

                // 自更新器状态卡（BG-08 独立主/次/取消动作 + R2-4 错误长词软换行）。
                let status_style = TextStyle {
                    font_size: 12.0,
                    weight: 400,
                    ..TextStyle::default()
                };
                if state.update_ui.phase == UpdateUiPhase::Failed {
                    col.text_wrap_colored(
                        NODE_UPDATE_STATUS,
                        state.update_ui.status_line.as_str(),
                        status_style.clone(),
                        Token::ERROR,
                    );
                } else {
                    col.text_muted_wrap(
                        NODE_UPDATE_STATUS,
                        state.update_ui.status_line.as_str(),
                        status_style.clone(),
                    );
                }
                col.row_wrap(NODE_UPDATE_ROW, 6.0, |row| {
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

                // 几何体预设切换。
                col.row_wrap(NODE_PRESET_ROW, 6.0, |row| {
                    row.button(
                        BTN_PRESET_TORUS,
                        ButtonDesc::toggle_button(
                            GeometryPreset::TorusKnot.label_for_locale(locale),
                            state.preset == GeometryPreset::TorusKnot,
                        ),
                    );
                    row.button(
                        BTN_PRESET_SPHERE,
                        ButtonDesc::toggle_button(
                            GeometryPreset::UvSphere.label_for_locale(locale),
                            state.preset == GeometryPreset::UvSphere,
                        ),
                    );
                    row.button(
                        BTN_PRESET_CUBE,
                        ButtonDesc::toggle_button(
                            GeometryPreset::BeveledCube.label_for_locale(locale),
                            state.preset == GeometryPreset::BeveledCube,
                        ),
                    );
                    row.button(
                        BTN_PRESET_LOOKDEV,
                        ButtonDesc::toggle_button(
                            GeometryPreset::LookDevR1.label_for_locale(locale),
                            state.preset == GeometryPreset::LookDevR1,
                        ),
                    );
                    row.button(
                        BTN_PRESET_MIXED_LOOKDEV,
                        ButtonDesc::toggle_button(
                            GeometryPreset::MixedStyleLookDev.label_for_locale(locale),
                            state.preset == GeometryPreset::MixedStyleLookDev,
                        ),
                    );
                });

                // 着色步进与 MatCap 纹理开关。
                col.row_wrap(NODE_SHADING_ROW, 6.0, |row| {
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
                        ),
                    );
                });

                // 3 档画质与主光阴影（非受光模式下提示仅受光模式生效，BG-10）。
                let shadows_usable = shading_mode_uses_shadows(state.viewport.shading_mode);
                col.row_wrap(NODE_QUALITY_ROW, 6.0, |row| {
                    row.button(
                        BTN_QUALITY_PREVIEW,
                        ButtonDesc::toggle_button(
                            strings.quality_preview,
                            state.quality_tier == RenderQualityTier::Preview,
                        ),
                    );
                    row.button(
                        BTN_QUALITY_STUDIO,
                        ButtonDesc::toggle_button(
                            strings.quality_studio,
                            state.quality_tier == RenderQualityTier::Studio,
                        ),
                    );
                    row.button(
                        BTN_QUALITY_ULTRA,
                        ButtonDesc::toggle_button(
                            strings.quality_ultra,
                            state.quality_tier == RenderQualityTier::Ultra,
                        ),
                    );
                    let mut shadow_btn = ButtonDesc::toggle_button(
                        strings.btn_shadows,
                        shadows_usable && state.shadows_enabled,
                    );
                    if !shadows_usable {
                        shadow_btn = shadow_btn.with_variant(ButtonVariant::Subtle);
                    }
                    row.button(BTN_TOGGLE_SHADOWS, shadow_btn);
                });
                if !shadows_usable {
                    col.text_muted_wrap(
                        NODE_SHADOWS_HINT,
                        strings.shadows_unlit_disabled_hint,
                        status_style,
                    );
                }

                // 动态光栅化状态与上轴切换。
                col.row_wrap(NODE_RASTER_ROW, 6.0, |row| {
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
                        ),
                    );
                });

                // 导航预设（全量多语言 + 保留自定义偏好，BG-04 / BG-06）。
                col.row_wrap(NODE_AXIS_NAV_ROW, 6.0, |row| {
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
                            ),
                        );
                    }
                });
                if has_custom_nav_params(&state.viewport.navigation) {
                    col.row_wrap(NODE_NAV_CUSTOM_ROW, 6.0, |row| {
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
                // 高级导航开关（BG-07）。
                col.row_wrap(NODE_NAV_ADV_ROW, 6.0, |row| {
                    row.button(
                        BTN_NAV_INVERT_Y,
                        ButtonDesc::toggle_button(
                            strings.nav_advanced_invert_y,
                            state.viewport.navigation.invert_y,
                        ),
                    );
                    row.button(
                        BTN_NAV_INERTIA,
                        ButtonDesc::toggle_button(
                            strings.nav_advanced_inertia,
                            state.viewport.navigation.inertia_enabled,
                        ),
                    );
                    row.button(
                        BTN_NAV_DRS,
                        ButtonDesc::toggle_button(
                            strings.nav_advanced_drs,
                            state.viewport.navigation.adaptive_resolution.enabled,
                        ),
                    );
                });

                // 顶点动画与自动转台开关。
                col.row_wrap(NODE_ANIM_ROW, 6.0, |row| {
                    row.button(
                        BTN_TOGGLE_ANIM,
                        ButtonDesc::toggle_button(strings.btn_vertex_anim, state.animate_vertices),
                    );
                    row.button(
                        BTN_TOGGLE_TURNTABLE,
                        ButtonDesc::toggle_button(
                            strings.btn_turntable,
                            state.viewport.turntable_enabled,
                        ),
                    );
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
        // 动态注册 CustomViewportPass v2 工厂（单窗、多窗、OffscreenTestHarness 与 DeviceLost 全自动闭环）。
        let host_for_factory = self.host.clone();
        ctx.register_viewport_pass_factory(SHOWCASE_VIEWPORT_ID, move || {
            Box::new(host_for_factory.build_pass())
        });

        upload_showcase_textures(&self.host);

        let mut settings = if self.persistent_settings {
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
            Some(NODE_TOOLBAR),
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
            // 方案 C：右侧检查器默认收起以保障 ≥88% 无遮挡 3D 视口面积。
            inspector_open: false,
            inspector_tab: InspectorTab::SceneUpdates,
            shading_picker_open: false,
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

        // 1. Tick 统一驱动相机过渡/惯性/Turntable 与可选顶点热更新动画；静止态返回 DirtyFlags::NONE。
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

        // 2. 响应窗口尺寸、标题栏、设置中心与 3D 视口事件。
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
                        let banner_rect =
                            Rect::new(0.0, TITLE_BAR_HEIGHT, state.last_window_size.x, 40.0);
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
                // 全局快捷键 Ctrl+, 打开或关闭统一设置中心。
                if modifiers.ctrl && !modifiers.alt && *key == AppKey::Character(',') {
                    let _ =
                        self.handle_title_bar_action(state, TitleBarAction::ToggleSettings, ctx);
                    changed = true;
                } else if state.active_view == ActiveView::Settings {
                    // 设置中心内按 Esc 立即返回 3D 视口。
                    if *key == AppKey::Escape {
                        state.active_view = ActiveView::Viewport;
                        changed = true;
                    }
                } else if *key == AppKey::Escape {
                    // Esc 三级优先级回滚（BG-03）：取消编辑 -> 关闭栈顶浮层/抽屉 -> 无操作。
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
                    // 非输入聚焦态：统一翻译视口与全局快捷键（BG-09）。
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

        // 3. 将 3D 视口下的非键盘、未被浮层消费且坐标有效的通用事件委派给 Viewport3DController。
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
        // 严守 0-FPS 休眠契约：view() 严格只读，绝不推进任何动画状态。
        let locale = state.settings.locale();
        let strings = SandboxStrings::for_locale(locale);
        let theme_pref = state.settings.theme_preference();
        let resolved_theme = resolve_theme_kind(theme_pref, view.ctx.theme == ThemeKind::Dark);
        let suppress_global_banner =
            state.active_view == ActiveView::Settings && state.settings.is_on_updates_page();

        let shell_desc = RawNodeDesc::container()
            .column()
            .width(Dim::percent(100.0))
            .height(Dim::percent(100.0))
            .fill(Token::CANVAS_BACKDROP.raw());

        view.container(NODE_WINDOW_SHELL, shell_desc, |shell| {
            // 1. 顶部无边框桌面自定义标题栏（贴边 46×32 窗口控制按钮 + 更新徽标 + 主题 + 语言 + 设置）。
            emit_showcase_title_bar(
                shell,
                TitleBarRenderParams {
                    settings_open: state.active_view == ActiveView::Settings,
                    theme_preference: theme_pref,
                    resolved_theme,
                    locale,
                    update_badge: self.updater.title_bar_badge_state(),
                },
            );

            // 2. 全局非侵入式更新横幅（按 ADR-0121 在设置中心 Updates 页自动抑制）。
            if !suppress_global_banner
                && let Some(banner_state) = self.updater.global_banner_state()
            {
                emit_showcase_update_banner(shell, banner_state, locale);
            }

            // 3. 主内容区：统一设置中心 或 3D PBR 交互主视口。
            if state.active_view == ActiveView::Settings {
                let settings_config = state
                    .settings
                    .view_config(shell.ctx.theme == ThemeKind::Dark);
                let mut view_state_snapshot = state.settings.controller().view_state().clone();
                let mut hooks = Viewport3DSettingsHooks {
                    snapshot: state.viewport_settings_snapshot(),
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
            // R2-1：窄窗展开覆盖抽屉时自动隐藏右上 6 轴姿态指示器与统计叠层，关闭后立即恢复。
            let hide_corner_huds = is_narrow && state.inspector_open;
            let effective_stats_collapsed = is_narrow || state.viewport.stats_collapsed;

            let root_desc = RawNodeDesc::container()
                .row()
                .flex_grow(1.0)
                .width(Dim::percent(100.0))
                .height(Dim::percent(100.0))
                .fill(Token::CANVAS_BACKDROP.raw());

            shell.container(NODE_ROOT, root_desc, |ui| {
                // 100% 满屏纯色 Solid 0px 3D 主视口 + 4 个受控 HUD 控件。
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
                    let shading_mode = state.viewport.shading_mode;
                    let shading_picker_open = state.shading_picker_open;
                    let show_grid = state.viewport.display.show_grid;
                    let show_aabb = state.viewport.display.show_aabb;
                    let turntable_enabled = state.viewport.turntable_enabled;
                    let camera_inspector_open = state.inspector_open;
                    let toolbar_labels = strings.toolbar_labels();
                    let stats_labels = strings.stats_overlay_labels();
                    let scale_unit_label = strings.scale_unit_label();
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

                            // HUD 1/4: OrientationGizmo3D（右上角六向方向球；窄窗抽屉展开时自动隐藏避让 R2-1）。
                            if !hide_corner_huds {
                                mount_custom_3d_widget(
                                    ov,
                                    NODE_GIZMO,
                                    full_overlay,
                                    move |emit_ctx, _| {
                                        vp_rect_cell.set(emit_ctx.rect);
                                        let desc = OrientationGizmo3DDesc::new(camera)
                                            .with_z(emit_ctx.z_base);
                                        emit_orientation_gizmo_3d(
                                            emit_ctx.key,
                                            emit_ctx.rect,
                                            &desc,
                                            emit_ctx.state,
                                        )
                                    },
                                );
                            }

                            // HUD 2/4: Viewport3DToolbar（左上角浮动工具栏，注入本地化标签与诚实选中态 BG-04/BG-05）。
                            mount_custom_3d_widget(
                                ov,
                                NODE_TOOLBAR,
                                full_overlay,
                                move |emit_ctx, text_ctx| {
                                    let desc = Viewport3DToolbarDesc::new()
                                        .with_shading_mode(shading_mode)
                                        .with_shading_picker_open(shading_picker_open)
                                        .with_projection(camera.projection)
                                        .with_show_grid(show_grid)
                                        .with_show_aabb(show_aabb)
                                        .with_turntable_enabled(turntable_enabled)
                                        .with_camera_inspector_open(camera_inspector_open)
                                        .with_labels(toolbar_labels)
                                        .with_z(emit_ctx.z_base);
                                    emit_viewport_3d_toolbar_with_shaper(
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

                            // HUD 3/4: Viewport3DStatsOverlay（窄窗自动折叠为单行胶囊，抽屉展开时隐藏 R2-1）。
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

                            // HUD 4/4: Viewport3DScaleBar（左下角世界空间比例尺）。
                            mount_custom_3d_widget(
                                ov,
                                NODE_SCALE_BAR,
                                full_overlay,
                                move |emit_ctx, text_ctx| {
                                    let mut desc =
                                        Viewport3DScaleBarDesc::new(camera).with_z(emit_ctx.z_base);
                                    desc.unit_label = scale_unit_label;
                                    emit_viewport_3d_scale_bar_with_shaper(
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

                            // R3 通用 3D 渲染调试检视面板（直接挂载 unbound-3d-ui 的 Viewport3DDebugInspectorPanel）。
                            if state.debug_inspector_open {
                                let mut panel_snapshot = state.debug_inspector_panel.clone();
                                panel_snapshot.sync_from_host(&self.host);
                                let panel_h = panel_snapshot
                                    .compute_layout(Rect::new(0.0, 0.0, 280.0, 420.0))
                                    .content_height
                                    .clamp(160.0, 520.0);
                                mount_custom_3d_widget(
                                    ov,
                                    NODE_DEBUG_INSPECTOR_PANEL,
                                    full_overlay,
                                    move |emit_ctx, text_ctx| {
                                        let panel_rect = Rect::new(
                                            emit_ctx.rect.origin.x + 12.0,
                                            emit_ctx.rect.origin.y + 60.0,
                                            280.0,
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

                // 方案 A：顶部居中紧凑高频浮岛工具条（检查器入口统一更名为 Inspector）。
                let top_bar_x = if is_narrow {
                    SAFE_MARGIN_PX
                } else {
                    (state.last_window_size.x * 0.5 - 260.0).max(SAFE_MARGIN_PX)
                };
                ui.floating_surface(
                    NODE_TOP_BAR,
                    FloatingSurfaceDesc::compact_toolbar(Vec2::new(
                        top_bar_x,
                        TITLE_BAR_HEIGHT + TOP_BAR_Y_PX,
                    )),
                    |bar| {
                        bar.button(
                            BTN_TOP_SHADING_TRIGGER,
                            ButtonDesc::toggle_button(
                                state.shading_label(),
                                state.shading_picker_open,
                            )
                            .compact(),
                        );
                        if !is_narrow {
                            bar.button(
                                BTN_TOP_PRESET_TORUS,
                                ButtonDesc::toggle_button(
                                    GeometryPreset::TorusKnot.label_for_locale(locale),
                                    state.preset == GeometryPreset::TorusKnot,
                                )
                                .compact(),
                            );
                            bar.button(
                                BTN_TOP_PRESET_SPHERE,
                                ButtonDesc::toggle_button(
                                    GeometryPreset::UvSphere.label_for_locale(locale),
                                    state.preset == GeometryPreset::UvSphere,
                                )
                                .compact(),
                            );
                            bar.button(
                                BTN_TOP_PRESET_CUBE,
                                ButtonDesc::toggle_button(
                                    GeometryPreset::BeveledCube.label_for_locale(locale),
                                    state.preset == GeometryPreset::BeveledCube,
                                )
                                .compact(),
                            );
                            bar.button(
                                BTN_TOP_PRESET_LOOKDEV,
                                ButtonDesc::toggle_button(
                                    GeometryPreset::LookDevR1.label_for_locale(locale),
                                    state.preset == GeometryPreset::LookDevR1,
                                )
                                .compact(),
                            );
                            bar.button(
                                BTN_TOP_PRESET_MIXED_LOOKDEV,
                                ButtonDesc::toggle_button(
                                    GeometryPreset::MixedStyleLookDev.label_for_locale(locale),
                                    state.preset == GeometryPreset::MixedStyleLookDev,
                                )
                                .compact(),
                            );
                            bar.button(
                                BTN_TOP_DEBUG_INSPECTOR,
                                ButtonDesc::toggle_button(
                                    strings.settings_item_debug_inspector,
                                    state.debug_inspector_open,
                                )
                                .compact(),
                            );
                        }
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

                // 12 种调试着色模式直选弹出层（BG-05）。
                if state.shading_picker_open {
                    ui.floating_surface(
                        NODE_TOP_SHADING_POPUP,
                        FloatingSurfaceDesc::column(Vec2::new(
                            top_bar_x,
                            TITLE_BAR_HEIGHT + SHADING_POPUP_Y_PX,
                        )),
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

                // 右侧三 Tab 检查器：窄窗 `<920px` 走覆盖式 `drawer_right`，宽屏走浮岛 `floating_surface`。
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
                        let island_x = (state.last_window_size.x - SIDEBAR_WIDTH - SAFE_MARGIN_PX)
                            .max(SAFE_MARGIN_PX);
                        let island_y = TITLE_BAR_HEIGHT + INSPECTOR_TOP_Y_PX;
                        let island_desc =
                            FloatingSurfaceDesc::column(Vec2::new(island_x, island_y));
                        ui.floating_surface(NODE_SIDEBAR, island_desc, |island| {
                            let wrap_desc = RawNodeDesc::container()
                                .column()
                                .width(Dim::px(SIDEBAR_WIDTH))
                                .height(Dim::px(
                                    (state.last_window_size.y - island_y - SAFE_MARGIN_PX)
                                        .max(240.0),
                                ));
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

                // 单通道可实时重译通知浮层（BG-04 / BG-06 / BG-08，禁堆叠 Toast）。
                if let Some(notice) = state.active_notice.render_for_locale(locale) {
                    let notice_y = (state.last_window_size.y - NOTICE_BOTTOM_Y_OFFSET_PX)
                        .max(TITLE_BAR_HEIGHT + TOP_BAR_Y_PX);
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

                // 快捷键帮助浮层（BG-09）。
                if state.shortcut_help_open {
                    let modal_w = 380.0;
                    let modal_x = ((state.last_window_size.x - modal_w) * 0.5).max(SAFE_MARGIN_PX);
                    let modal_y =
                        (state.last_window_size.y * 0.16).max(TITLE_BAR_HEIGHT + TOP_BAR_Y_PX);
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

                // 恢复导航预设默认值二次确认浮层（BG-06）。
                if let Some(target_preset) = state.nav_confirm.pending_preset() {
                    let modal_w = 360.0;
                    let modal_x = ((state.last_window_size.x - modal_w) * 0.5).max(SAFE_MARGIN_PX);
                    let modal_y =
                        (state.last_window_size.y * 0.30).max(TITLE_BAR_HEIGHT + TOP_BAR_Y_PX);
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
            let expected = if preset == GeometryPreset::LookDevR1 {
                14
            } else {
                3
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

        // 默认静止态必须处于 0-FPS 休眠，Tick 返回 DirtyFlags::NONE；方案 C 检查器默认收起。
        assert!(state.is_idle());
        assert!(!state.inspector_open);
        assert_eq!(state.active_view, ActiveView::Viewport);
        let idle_outcome = app.reduce(&mut state, AppEvent::Tick { dt: 1.0 / 60.0 }, &mut ctx);
        assert_eq!(idle_outcome.dirty, DirtyFlags::NONE);
        assert_eq!(state.anim_phase, 0.0);

        // 开启顶点动画后 Tick 推进相位并返回 DirtyFlags::PAINT。
        app.set_animate_vertices(&mut state, true);
        assert!(!state.is_idle());
        let active_outcome = app.reduce(&mut state, AppEvent::Tick { dt: 0.1 }, &mut ctx);
        assert_eq!(active_outcome.dirty, DirtyFlags::PAINT);
        assert!(state.anim_phase > 0.0);

        // 关闭后立刻恢复 0-FPS 休眠。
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

        // 默认折叠相机检视器，且微尺度地面高程按包围半径比例偏移而非固定 -0.05。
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

        // 打开抽屉后按 Esc 优先关闭抽屉；若同时打开着色直选弹层，先关弹层再关抽屉。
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

        // 自定义导航参数在切换预设后不得被静默覆盖。
        state.viewport.navigation.invert_y = true;
        assert!(app.handle_button_click(&mut state, BTN_NAV_BLENDER));
        assert_eq!(
            state.viewport.navigation.preset,
            Viewport3DNavigationPreset::Blender
        );
        assert!(state.viewport.navigation.invert_y);
        assert!(state.active_notice.active().is_some());

        // 非受光模式下点击阴影开关不应修改 shadows_enabled，而是给出原因提示。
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

        // 按一次 G 应仅翻转一次地面网格显隐。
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

        // 按一次 P 应仅切换一次投影模式（无双触发，且不再冲突死代码）。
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

        // 连续两次修改着色模式后，按一次 Ctrl+Z 应仅回退一步。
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

        // 最小化 (0,0)、负尺寸、NaN 与 Inf 尺寸不得污染 last_window_size 且不触发无效重绘。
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

        // 超大尺寸应被夹紧到安全上限 MAX_WINDOW_DIM_PX。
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

        // 非有限指针坐标不得触发重绘或污染相机。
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

        // 顶点动画在极端 dt（NaN / Inf / 负值 / 休眠恢复超大值）下必须安全夹紧并归一化相位。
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
        // 超大坐标下 f64 半径计算不应溢出成 NaN/Inf。
        let huge = compute_ground_elevation([-1e20, -1e20, -1e20], [1e20, 1e20, 1e20], UpAxis::YUp);
        assert!(huge.is_finite() && huge < -1e20);

        // 极端步长循环着色模式不得发生整数溢出。
        let mut app = ShowcaseApp::new();
        let mut ctx = AppContext::new(Vec2::new(1280.0, 800.0));
        let mut state = app.init(&mut ctx);
        app.cycle_debug_mode(&mut state, isize::MAX);
        app.cycle_debug_mode(&mut state, isize::MIN);
        assert!(DebugShadingMode::ALL.contains(&state.viewport.shading_mode));
    }
}
