//! `unbound-3d-sandbox`：官方 3D PBR / IBL / 阴影 / 调试着色 Showcase 应用库。
//!
//! 完整串联 `unbound-3d` 四层架构（`core` -> `render` -> `host` + `ui`）与 `unbound-app::Application`：
//! - 主舞台通过 `mount_viewport_3d_with_overlay` 挂载 `CustomViewport` 与 4 个内嵌 HUD 控件
//!   （`OrientationGizmo3D`、`Viewport3DToolbar`、`Viewport3DStatsOverlay`、`Viewport3DScaleBar`）；
//! - 侧边检视面板挂载 2 个独立 3D 控件（`Viewport3DCameraInspector`、`LightDirectionPad3D`）
//!   以及几何体预设、12 种 `DebugShadingMode`、3 档画质/阴影、光栅态、`YUp`/`ZUp` 与 DCC 导航预设控制；
//! - 通过 `unbound-3d-ui` 的 `host-bridge` 特性将 `Viewport3DState` 无损同步至 `Viewport3DHostController`；
//! - 严格遵守 0-FPS 休眠契约：绝不在 `view()` 中自增动画状态，顶点热更新、Turntable 与相机平滑过渡
//!   统一由 `AppEvent::Tick { dt }` 调度，静止态返回 `DirtyFlags::NONE`。

pub mod i18n;
pub mod scenes;
pub mod updater;

use std::cell::Cell;
use std::rc::Rc;

use crate::i18n::SandboxStrings;
use crate::updater::{ShowcaseUpdater, UpdateActionOutcome, UpdateUiProjection};
use unbound_3d_core::{
    CullMode, DebugShadingMode, FrameVertexUpdate, FrontFace, LightingConfig, OrbitCamera,
    RenderQualityTier, UpAxis,
};
use unbound_3d_host::Viewport3DHostController;
use unbound_3d_ui::{
    CameraInspectorPart, LightDirectionPad3DDesc, LightDirectionPadPart, OrientationGizmo3DDesc,
    Viewport3DCameraInspectorDesc, Viewport3DController, Viewport3DDesc, Viewport3DDisplaySettings,
    Viewport3DNavigationConfig, Viewport3DNavigationPreset, Viewport3DNodeBindings,
    Viewport3DScaleBarDesc, Viewport3DState, Viewport3DStateHostExt, Viewport3DStatsData,
    Viewport3DStatsOverlayDesc, Viewport3DToolbarDesc, camera_inspector_drag_event,
    camera_inspector_event_for_hit, emit_light_direction_pad_3d_with_shaper,
    emit_orientation_gizmo_3d, emit_viewport_3d_camera_inspector_with_shaper,
    emit_viewport_3d_scale_bar_with_shaper, emit_viewport_3d_stats_overlay_with_shaper,
    emit_viewport_3d_toolbar_with_shaper, light_pad_event_for_interaction,
    light_pad_event_for_part, mount_custom_3d_widget, mount_viewport_3d_with_overlay,
};
use unbound_app::prelude::{
    AlignX, AlignY, AppContext, AppEvent, AppKey, Application, ButtonDesc, Dim, DirtyFlags,
    EventOutcome, PointerButton, RawNodeDesc, Rect, ScrollViewConfig, TextCtx, Token, Vec2,
    ViewBuilder,
};
use unbound_gpu::ViewportId;
use unbound_text::GlyphQuad;

use crate::scenes::{GeometryPreset, TEX_MATCAP, build_preset_scene, upload_showcase_textures};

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
/// 侧边栏独立相机检视器节点键。
pub const NODE_CAMERA_INSPECTOR: u64 = 21_000;
/// 侧边栏独立光照方向与 IBL 面板节点键。
pub const NODE_LIGHT_PAD: u64 = 22_000;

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
const NODE_RASTER_ROW: u64 = 2_050;
const NODE_AXIS_NAV_ROW: u64 = 2_060;
const NODE_ANIM_ROW: u64 = 2_070;
const NODE_UPDATE_STATUS: u64 = 2_080;
const NODE_UPDATE_ROW: u64 = 2_081;

const BTN_PRESET_TORUS: u64 = 3_001;
const BTN_PRESET_SPHERE: u64 = 3_002;
const BTN_PRESET_CUBE: u64 = 3_003;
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
const BTN_TOGGLE_ANIM: u64 = 3_050;
const BTN_TOGGLE_TURNTABLE: u64 = 3_051;
const BTN_TOGGLE_MATCAP: u64 = 3_052;
const BTN_UPDATE_PRIMARY: u64 = 3_060;
const BTN_UPDATE_SECONDARY: u64 = 3_061;

const SIDEBAR_WIDTH: f32 = 316.0;

/// 按包围盒包围球半径比例计算地面网格高程偏移（覆盖微米级至超大尺度）。
fn compute_ground_elevation(min: [f32; 3], max: [f32; 3], up_axis: UpAxis) -> f32 {
    let dx = max[0] - min[0];
    let dy = max[1] - min[1];
    let dz = max[2] - min[2];
    let bounds_radius = 0.5 * (dx * dx + dy * dy + dz * dz).sqrt();
    let offset = (bounds_radius * 0.02).max(1e-6);
    match up_axis {
        UpAxis::YUp => min[1] - offset,
        UpAxis::ZUp => min[2] - offset,
    }
}

/// 官方 3D Showcase 运行时状态（纯 CPU 权威状态，经由 `host-bridge` 同步至 GPU 宿主）。
pub struct ShowcaseState {
    /// 3D 视口权威交互状态机（相机、12 种着色模式、光照、显示、Turntable、过渡与惯性）。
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
}

impl ShowcaseState {
    /// 返回当前应用是否处于静止态（允许宿主严格 0-FPS 休眠）。
    #[must_use]
    pub fn is_idle(&self) -> bool {
        !self.animate_vertices && !self.viewport.is_animating()
    }

    fn shading_label(&self) -> &'static str {
        match self.viewport.shading_mode {
            DebugShadingMode::SolidLit => "SolidLit",
            DebugShadingMode::Wireframe => "Wireframe",
            DebugShadingMode::Normals => "Normals",
            DebugShadingMode::PointCloud => "PointCloud",
            DebugShadingMode::Faceted => "Faceted",
            DebugShadingMode::SolidWithWireframe => "Solid+Wire",
            DebugShadingMode::UvChecker => "UvChecker",
            DebugShadingMode::Tangent => "Tangent",
            DebugShadingMode::VertexColor => "VertexColor",
            DebugShadingMode::Depth => "Depth",
            DebugShadingMode::Overdraw => "Overdraw",
            DebugShadingMode::MatCap => "MatCap",
        }
    }

    /// 切换几何体预设、重建多子网格并同步至宿主控制器。
    pub fn load_preset(&mut self, preset: GeometryPreset, host: &Viewport3DHostController) {
        self.preset = preset;
        let mesh = build_preset_scene(preset);
        self.base_positions = mesh.vertices.iter().map(|v| v.position).collect();
        self.base_normals = mesh.vertices.iter().map(|v| v.normal).collect();
        self.vertex_count = mesh.vertices.len() as u32;
        self.triangle_count = (mesh.indices.len() / 3) as u32;
        if let Some(bounds) = mesh.bounds {
            self.viewport.set_bounds(Some((bounds.min, bounds.max)));
            self.viewport.display.ground_elevation =
                compute_ground_elevation(bounds.min, bounds.max, self.viewport.up_axis());
        }
        self.anim_phase = 0.0;
        host.set_mesh(mesh);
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

    /// 将全部权威状态与光栅/画质设置无损同步至宿主控制器。
    pub fn sync_all_to_host(&self, host: &Viewport3DHostController) {
        self.viewport.sync_to_host(host);
        host.set_quality_tier(self.quality_tier);
        host.set_shadows_enabled(self.shadows_enabled);
        host.set_cull_mode(self.cull_mode);
        host.set_front_face(self.front_face);
    }

    fn step_vertex_animation(&mut self, dt: f32, host: &Viewport3DHostController) -> bool {
        if !self.animate_vertices || !dt.is_finite() || dt <= 0.0 || self.base_positions.is_empty()
        {
            return false;
        }
        self.anim_phase += dt * 1.8;
        let pulse = 1.0 + 0.07 * self.anim_phase.sin();
        let animated: Vec<[f32; 3]> = self
            .base_positions
            .iter()
            .zip(self.base_normals.iter())
            .map(|(p, n)| {
                let wave = 0.035 * (p[1] * 4.0 + self.anim_phase).sin();
                [
                    p[0] * pulse + n[0] * wave,
                    p[1] + n[1] * wave,
                    p[2] * pulse + n[2] * wave,
                ]
            })
            .collect();
        host.update_frame_vertices(FrameVertexUpdate::new(animated));
        true
    }
}

/// 基于 `unbound_app::Application` 的官方 3D Showcase 应用入口。
pub struct ShowcaseApp {
    host: Viewport3DHostController,
    updater: ShowcaseUpdater,
}

impl Default for ShowcaseApp {
    fn default() -> Self {
        Self::new()
    }
}

impl ShowcaseApp {
    /// 创建新的官方 3D Showcase 应用实例。
    #[must_use]
    pub fn new() -> Self {
        let host = Viewport3DHostController::new(SHOWCASE_VIEWPORT_ID)
            .with_debug_label("unbound-3d-official-showcase");
        Self {
            host,
            updater: ShowcaseUpdater::new_default(),
        }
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
        state.viewport.shading_mode = mode;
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
        let current = DebugShadingMode::ALL
            .iter()
            .position(|&m| m == state.viewport.shading_mode)
            .unwrap_or(0) as isize;
        let next = (current + step).rem_euclid(len) as usize;
        state.viewport.shading_mode = DebugShadingMode::ALL[next];
        state.sync_all_to_host(&self.host);
    }

    fn handle_button_click(&self, state: &mut ShowcaseState, node: u64) -> bool {
        match node {
            BTN_PRESET_TORUS => {
                state.load_preset(GeometryPreset::TorusKnot, &self.host);
                true
            }
            BTN_PRESET_SPHERE => {
                state.load_preset(GeometryPreset::UvSphere, &self.host);
                true
            }
            BTN_PRESET_CUBE => {
                state.load_preset(GeometryPreset::BeveledCube, &self.host);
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
                state.viewport.navigation = Viewport3DNavigationConfig::default()
                    .with_preset(Viewport3DNavigationPreset::Standard);
                true
            }
            BTN_NAV_BLENDER => {
                state.viewport.navigation = Viewport3DNavigationConfig::default()
                    .with_preset(Viewport3DNavigationPreset::Blender);
                true
            }
            BTN_NAV_MAYA => {
                state.viewport.navigation = Viewport3DNavigationConfig::default()
                    .with_preset(Viewport3DNavigationPreset::Maya);
                true
            }
            BTN_TOGGLE_ANIM => {
                state.animate_vertices = !state.animate_vertices;
                true
            }
            BTN_TOGGLE_TURNTABLE => {
                state.viewport.turntable_enabled = !state.viewport.turntable_enabled;
                true
            }
            BTN_TOGGLE_MATCAP => {
                state.custom_matcap_enabled = !state.custom_matcap_enabled;
                state.viewport.display.matcap_texture_id =
                    state.custom_matcap_enabled.then_some(TEX_MATCAP);
                state.sync_all_to_host(&self.host);
                true
            }
            _ => false,
        }
    }
}

fn shape_with_text_ctx(
    text_ctx: &mut TextCtx<'_>,
    text: &str,
    origin: Vec2,
    font_size: f32,
) -> Vec<GlyphQuad> {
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

        let mut state = ShowcaseState {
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
            last_viewport_rect: Rc::new(Cell::new(Rect::ZERO)),
            last_camera_inspector_rect: Rc::new(Cell::new(Rect::ZERO)),
            last_light_pad_rect: Rc::new(Cell::new(Rect::ZERO)),
            active_inspector_drag: None,
            active_light_pad_drag: None,
            update_ui: self.updater.ui_projection(),
        };
        let _ = self.updater.on_startup();
        state.update_ui = self.updater.ui_projection();
        state.load_preset(GeometryPreset::TorusKnot, &self.host);
        state
    }

    fn reduce(
        &mut self,
        state: &mut Self::State,
        event: AppEvent,
        ctx: &mut AppContext,
    ) -> EventOutcome {
        // 1. Tick 统一驱动相机过渡/惯性/Turntable 与可选顶点热更新动画；静止态返回 DirtyFlags::NONE（严格 0-FPS 休眠）。
        if let AppEvent::Tick { dt } = event {
            let mut changed = state
                .controller
                .handle_app_event(&event, &mut state.viewport, ctx);
            if state.step_vertex_animation(dt, &self.host) {
                changed = true;
            }
            let next_update_ui = self.updater.ui_projection();
            let update_ui_changed = next_update_ui != state.update_ui;
            if update_ui_changed {
                state.update_ui = next_update_ui;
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

        // 2. 处理侧边栏 CameraInspector 与 LightDirectionPad3D 滑条/半球拖拽交互。
        match &event {
            AppEvent::PointerDown {
                pos,
                target: Some(hit_node),
                button: PointerButton::Left,
                ..
            } => {
                if let Some(part) =
                    CameraInspectorPart::from_hit_node(NODE_CAMERA_INSPECTOR, *hit_node)
                    && part.is_slider_track()
                {
                    let rect = state.last_camera_inspector_rect.get();
                    if let Some(ev) =
                        camera_inspector_drag_event(part, *pos, rect, &state.viewport.camera)
                        && state.viewport.apply_event(&ev)
                    {
                        changed = true;
                    }
                    state.active_inspector_drag = Some(part);
                    ctx.request_capture(NODE_CAMERA_INSPECTOR);
                } else if let Some(part) =
                    LightDirectionPadPart::from_hit_node(NODE_LIGHT_PAD, *hit_node)
                {
                    let pad_desc = LightDirectionPad3DDesc::from_lighting(
                        &state.viewport.lighting,
                        &state.viewport.display,
                    );
                    let rect = state.last_light_pad_rect.get();
                    if let Some(ev) = light_pad_event_for_part(part, *pos, rect, &pad_desc)
                        && state.viewport.apply_event(&ev)
                    {
                        changed = true;
                    }
                    state.active_light_pad_drag = Some(part);
                    ctx.request_capture(NODE_LIGHT_PAD);
                }
            }
            AppEvent::PointerMove { pos, .. } => {
                if let Some(part) = state.active_inspector_drag {
                    let rect = state.last_camera_inspector_rect.get();
                    if let Some(ev) =
                        camera_inspector_drag_event(part, *pos, rect, &state.viewport.camera)
                        && state.viewport.apply_event(&ev)
                    {
                        changed = true;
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
                    ctx.release_capture();
                }
            }
            AppEvent::Click { node, pos, .. } => {
                if *node == BTN_UPDATE_PRIMARY {
                    if matches!(
                        self.updater.handle_primary_click(),
                        UpdateActionOutcome::RequestAppExit(_)
                    ) {
                        ctx.exit_app();
                    }
                    state.update_ui = self.updater.ui_projection();
                    changed = true;
                } else if *node == BTN_UPDATE_SECONDARY {
                    let _ = self.updater.handle_secondary_click();
                    state.update_ui = self.updater.ui_projection();
                    changed = true;
                } else if self.handle_button_click(state, *node) {
                    changed = true;
                } else if let Some(ev) = camera_inspector_event_for_hit(
                    NODE_CAMERA_INSPECTOR,
                    *node,
                    *pos,
                    state.last_camera_inspector_rect.get(),
                    &state.viewport.camera,
                ) {
                    if state.viewport.apply_event(&ev) {
                        changed = true;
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
                    ) && state.viewport.apply_event(&ev)
                    {
                        changed = true;
                    }
                }
            }
            AppEvent::Key {
                key,
                pressed: true,
                modifiers,
            } if !modifiers.ctrl && !modifiers.alt && !modifiers.meta => match key {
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
                AppKey::Character(ch) if ch.eq_ignore_ascii_case(&'p') => {
                    let next = state.preset.next();
                    state.load_preset(next, &self.host);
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
                _ => {}
            },
            _ => {}
        }

        // 3. 将通用事件委派给 Viewport3DController（处理视口轨道/平移/缩放、Gizmo、Toolbar、Stats 与快捷键 F/R/5/1/3/7）。
        if state
            .controller
            .handle_app_event(&event, &mut state.viewport, ctx)
        {
            changed = true;
        }

        if changed {
            state.sync_all_to_host(&self.host);
            EventOutcome::new(DirtyFlags::ALL)
        } else {
            EventOutcome::new(DirtyFlags::NONE)
        }
    }

    fn view(&mut self, state: &Self::State, view: &mut ViewBuilder<'_>) {
        // 严守 0-FPS 休眠契约：view() 严格只读，绝不推进任何动画状态。
        let locale = unbound_i18n::global_locale();
        let strings = SandboxStrings::for_locale(locale);
        let root_desc = RawNodeDesc::container()
            .row()
            .width(Dim::percent(100.0))
            .height(Dim::percent(100.0))
            .fill(Token::SURFACE.raw());

        view.container(NODE_ROOT, root_desc, |ui| {
            // 左侧主 3D 舞台区：挂载 CustomViewport + 4 个内嵌 HUD 控件。
            let stage_desc = RawNodeDesc::container()
                .flex_grow(1.0)
                .height(Dim::percent(100.0))
                .fill(Token::SURFACE.raw());
            ui.container(NODE_STAGE, stage_desc, |stage_ui| {
                // 宿主离屏目标恒定保持 1.0x 原生分辨率，由内部 HDR 单一路径承担 render_scale 缩放。
                let vp_desc =
                    Viewport3DDesc::new(SHOWCASE_VIEWPORT_ID).with_alt(strings.viewport_alt);
                let vp_node_desc = RawNodeDesc::container()
                    .width(Dim::percent(100.0))
                    .height(Dim::percent(100.0));

                let camera = state.viewport.camera;
                let shading_mode = state.viewport.shading_mode;
                let show_grid = state.viewport.display.show_grid;
                let show_aabb = state.viewport.display.show_aabb;
                let turntable_enabled = state.viewport.turntable_enabled;
                let camera_inspector_open = state.viewport.camera_inspector_open;
                let stats_collapsed = state.viewport.stats_collapsed;
                let bounds_size = state.viewport.bounds.map_or([0.0, 0.0, 0.0], |(min, max)| {
                    [max[0] - min[0], max[1] - min[1], max[2] - min[2]]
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

                        // HUD 1/4: OrientationGizmo3D（右上角六向方向球）。
                        mount_custom_3d_widget(ov, NODE_GIZMO, full_overlay, move |emit_ctx, _| {
                            vp_rect_cell.set(emit_ctx.rect);
                            let desc = OrientationGizmo3DDesc::new(camera).with_z(emit_ctx.z_base);
                            emit_orientation_gizmo_3d(
                                emit_ctx.key,
                                emit_ctx.rect,
                                &desc,
                                emit_ctx.state,
                            )
                        });

                        // HUD 2/4: Viewport3DToolbar（左上角浮动工具栏，含 12 种着色模式循环）。
                        mount_custom_3d_widget(
                            ov,
                            NODE_TOOLBAR,
                            full_overlay,
                            move |emit_ctx, text_ctx| {
                                let desc = Viewport3DToolbarDesc::new()
                                    .with_shading_mode(shading_mode)
                                    .with_projection(camera.projection)
                                    .with_show_grid(show_grid)
                                    .with_show_aabb(show_aabb)
                                    .with_turntable_enabled(turntable_enabled)
                                    .with_camera_inspector_open(camera_inspector_open)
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

                        // HUD 3/4: Viewport3DStatsOverlay（左下角几何/渲染统计叠层）。
                        mount_custom_3d_widget(
                            ov,
                            NODE_STATS,
                            full_overlay,
                            move |emit_ctx, text_ctx| {
                                let desc = Viewport3DStatsOverlayDesc::new(stats_data)
                                    .with_expanded_override(Some(!stats_collapsed))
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

                        // HUD 4/4: Viewport3DScaleBar（右下角世界空间比例尺）。
                        mount_custom_3d_widget(
                            ov,
                            NODE_SCALE_BAR,
                            full_overlay,
                            move |emit_ctx, text_ctx| {
                                let desc =
                                    Viewport3DScaleBarDesc::new(camera).with_z(emit_ctx.z_base);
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
                    },
                );
            });

            // 右侧控制与独立 3D 检视器侧边栏。
            let sidebar_desc = RawNodeDesc::container()
                .column()
                .width(Dim::px(SIDEBAR_WIDTH))
                .height(Dim::percent(100.0))
                .fill(Token::SURFACE_RAISED.raw());
            ui.container(NODE_SIDEBAR, sidebar_desc, |sb| {
                sb.scroll_view(
                    NODE_SIDEBAR_SCROLL,
                    ScrollViewConfig::vertical(),
                    |scroll| {
                        let body_desc = RawNodeDesc::container()
                            .column()
                            .width(Dim::percent(100.0))
                            .gap(8.0);
                        scroll.container(NODE_SIDEBAR_BODY, body_desc, |col| {
                            col.text_primary(NODE_TITLE, strings.app_title, 15.0, 600);

                            let diag = self.host.diagnostics();
                            col.text_muted(
                                NODE_DIAG_LINE_1,
                                strings.fmt_diag_line_1(
                                    state.shading_label(),
                                    diag.last_shadow_resolution,
                                    format!("{:?}", state.quality_tier),
                                ),
                                11.5,
                            );
                            col.text_muted(
                                NODE_DIAG_LINE_2,
                                strings.fmt_diag_line_2(
                                    diag.rendered_frames,
                                    format!("{:?}", state.viewport.up_axis()),
                                    diag.last_vram_bytes / 1024,
                                ),
                                11.5,
                            );

                            // 自更新状态与一键检查/下载/重启交接入口。
                            col.text_muted(
                                NODE_UPDATE_STATUS,
                                state.update_ui.status_line.clone(),
                                11.5,
                            );
                            col.row_wrap(NODE_UPDATE_ROW, 6.0, |row| {
                                row.button(
                                    BTN_UPDATE_PRIMARY,
                                    ButtonDesc::new(
                                        Rect::ZERO,
                                        state.update_ui.primary_label.clone(),
                                    ),
                                );
                                if let Some(secondary) = &state.update_ui.secondary_label {
                                    row.button(
                                        BTN_UPDATE_SECONDARY,
                                        ButtonDesc::new(Rect::ZERO, secondary.clone()),
                                    );
                                }
                            });

                            // 几何体预设切换（TorusKnot / UV Sphere / BeveledCube）。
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
                            });

                            // 12 种调试着色模式切换与 MatCap 切换。
                            col.row_wrap(NODE_SHADING_ROW, 6.0, |row| {
                                row.button(
                                    BTN_SHADING_PREV,
                                    ButtonDesc::new(Rect::ZERO, strings.btn_prev_mode),
                                );
                                row.button(
                                    BTN_SHADING_NEXT,
                                    ButtonDesc::new(
                                        Rect::ZERO,
                                        strings.fmt_btn_next_mode(state.shading_label()),
                                    ),
                                );
                                row.button(
                                    BTN_TOGGLE_MATCAP,
                                    ButtonDesc::toggle_button(
                                        strings.btn_matcap_tex,
                                        state.custom_matcap_enabled,
                                    ),
                                );
                            });

                            // 3 档画质与主光阴影。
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
                                row.button(
                                    BTN_TOGGLE_SHADOWS,
                                    ButtonDesc::toggle_button(
                                        strings.btn_shadows,
                                        state.shadows_enabled,
                                    ),
                                );
                            });

                            // 动态光栅化状态（CullMode / FrontFace）与 YUp/ZUp。
                            col.row_wrap(NODE_RASTER_ROW, 6.0, |row| {
                                row.button(
                                    BTN_CYCLE_CULL,
                                    ButtonDesc::new(
                                        Rect::ZERO,
                                        strings.fmt_btn_cull_mode(format!("{:?}", state.cull_mode)),
                                    ),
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
                                    ),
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

                            // DCC 导航预设切换（Standard / Blender / Maya）。
                            col.row_wrap(NODE_AXIS_NAV_ROW, 6.0, |row| {
                                let preset = state.viewport.navigation.preset;
                                row.button(
                                    BTN_NAV_STANDARD,
                                    ButtonDesc::toggle_button(
                                        strings.nav_standard,
                                        preset == Viewport3DNavigationPreset::Standard,
                                    ),
                                );
                                row.button(
                                    BTN_NAV_BLENDER,
                                    ButtonDesc::toggle_button(
                                        "Blender",
                                        preset == Viewport3DNavigationPreset::Blender,
                                    ),
                                );
                                row.button(
                                    BTN_NAV_MAYA,
                                    ButtonDesc::toggle_button(
                                        "Maya",
                                        preset == Viewport3DNavigationPreset::Maya,
                                    ),
                                );
                            });

                            // 顶点动画与自动旋转（Turntable）开关（均由 Tick 驱动，关闭时严格 0-FPS 休眠）。
                            col.row_wrap(NODE_ANIM_ROW, 6.0, |row| {
                                row.button(
                                    BTN_TOGGLE_ANIM,
                                    ButtonDesc::toggle_button(
                                        strings.btn_vertex_anim,
                                        state.animate_vertices,
                                    ),
                                );
                                row.button(
                                    BTN_TOGGLE_TURNTABLE,
                                    ButtonDesc::toggle_button(
                                        strings.btn_turntable,
                                        state.viewport.turntable_enabled,
                                    ),
                                );
                            });

                            // 独立侧边控件 1/2: 折叠式 Viewport3DCameraInspector（由工具栏第 8 项按需展开）。
                            if state.viewport.camera_inspector_open {
                                let cam_snapshot = state.viewport.camera;
                                let cam_rect_cell = Rc::clone(&state.last_camera_inspector_rect);
                                let cam_node_desc =
                                    RawNodeDesc::container().width(Dim::percent(100.0)).height(
                                        Dim::px(Viewport3DCameraInspectorDesc::preferred_height()),
                                    );
                                mount_custom_3d_widget(
                                    col,
                                    NODE_CAMERA_INSPECTOR,
                                    cam_node_desc,
                                    move |emit_ctx, text_ctx| {
                                        cam_rect_cell.set(emit_ctx.rect);
                                        let desc = Viewport3DCameraInspectorDesc::new(cam_snapshot)
                                            .with_z(emit_ctx.z_base);
                                        emit_viewport_3d_camera_inspector_with_shaper(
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

                            // 独立侧边控件 2/2: LightDirectionPad3D（主光方向 + 曝光 + IBL 旋转/强度）。
                            let lighting_snapshot = state.viewport.lighting;
                            let display_snapshot = state.viewport.display;
                            let pad_height = LightDirectionPad3DDesc::from_lighting(
                                &lighting_snapshot,
                                &display_snapshot,
                            )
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
                                    .with_z(emit_ctx.z_base);
                                    emit_light_direction_pad_3d_with_shaper(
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
                        });
                    },
                );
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
            assert_eq!(mesh.submeshes.len(), 3);
            assert_eq!(mesh.materials.len(), 3);
            assert!(mesh.bounds.is_some());
        }
    }

    #[test]
    fn showcase_starts_in_zero_fps_idle_state_and_ticks_only_when_animated() {
        let mut app = ShowcaseApp::new();
        let mut ctx = AppContext::new(Vec2::new(1280.0, 800.0));
        let mut state = app.init(&mut ctx);

        // 默认静止态必须处于 0-FPS 休眠，Tick 返回 DirtyFlags::NONE。
        assert!(state.is_idle());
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
}
