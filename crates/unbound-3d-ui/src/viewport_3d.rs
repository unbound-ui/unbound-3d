//! 3D 视口控件：面向离线或实时 3D 渲染目标的纹理承载、交互手势追踪与状态机发射器。
//!
//! 本模块提供：
//! - [`Viewport3DDesc`]：声明 3D 视口尺寸、圆角、边框、渲染缩放与绑定纹理槽位；
//! - [`emit_viewport_3d`]：在所有 24 种 [`ControlState`] 组合下发射恒定 2 个图元
//!   （内容表面/占位表面、边框描边），并按 `focus_visible` 声明式上报 [`FocusVisualSpec`]；
//! - [`Viewport3DPointerTracker`]：将左键轨道旋转（Orbit）、右键/Shift+左键平移（Pan）
//!   与滚轮缩放（Zoom）统一归一化为逻辑像素增量事件 [`Viewport3DGestureEvent`]。

use accesskit::Role;
pub use unbound_3d_core::{
    CameraConstraints, CameraPresetTransition, ClipPlaneMode, DebugShadingMode, OrbitCamera,
    ProjectionMode, UpAxis, ViewPreset,
};
use unbound_a11y::A11yNode;
use unbound_gpu::data::{GpuPayload, GpuPrimitiveInstance, PrimType, SubElement};
use unbound_input::{CursorKind, HitRegion, PointerButton, Shape};
use unbound_math::{Rect, Vec2};
use unbound_text::GlyphQuad;
use unbound_theme::Token;
pub use unbound_widgets::{
    CustomViewportDesc, ViewportId, clamp_render_scale, compute_viewport_physical_extent,
};

use crate::orientation_gizmo_3d::{OrientationGizmo3DDesc, emit_orientation_gizmo_3d};
use crate::viewport_3d_scale_bar::{
    Viewport3DScaleBarDesc, emit_viewport_3d_scale_bar_with_shaper,
};
use crate::viewport_3d_stats_overlay::{
    Viewport3DStatsOverlayDesc, emit_viewport_3d_stats_overlay_with_shaper,
};
use crate::viewport_3d_toolbar::{Viewport3DToolbarDesc, emit_viewport_3d_toolbar_with_shaper};
use unbound_widgets::CONTROL_LAYER;
use unbound_widgets::primitive::instance;
use unbound_widgets::{ControlState, FocusVisualSpec, PointerPhase, WidgetOutput};

/// 3D 视口默认圆角半径（对齐 WinUI `OverlayCornerRadius = 8px`）。
pub const VIEWPORT_3D_RADIUS: f32 = 8.0;

/// 3D 视口默认绘制顺序键（与 [`crate::image::ImageDesc`] 对齐）。
pub const VIEWPORT_3D_DEFAULT_Z: u16 = 690;

/// 3D 视口交互手势增量（已按 DPI 缩放归一化到逻辑像素）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Viewport3DGesture {
    /// 轨道相机旋转增量（逻辑像素）。
    OrbitDelta { dx: f32, dy: f32 },
    /// 视口平面平移增量（逻辑像素）。
    PanDelta { dx: f32, dy: f32 },
    /// 滚轮缩放增量（逻辑像素）。
    ZoomDelta { delta: f32 },
}

/// 绑定了目标 [`ViewportId`] 的 3D 视口手势事件。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Viewport3DGestureEvent {
    /// 目标视口标识。
    pub viewport_id: ViewportId,
    /// 本次交互产生的手势增量。
    pub gesture: Viewport3DGesture,
}

/// Industry-standard 3D viewport pointer navigation presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Viewport3DNavigationPreset {
    /// Default desktop preset: Left = Orbit, Right/Middle/Shift+Left = Pan, Wheel = Zoom.
    #[default]
    Standard,
    /// Blender preset: Middle = Orbit, Shift+Middle = Pan, Ctrl+Middle = Zoom/Dolly, Wheel = Zoom.
    Blender,
    /// Maya preset: Alt+Left = Orbit, Alt+Middle = Pan, Alt+Right = Zoom/Dolly, Wheel = Zoom.
    Maya,
}

/// 自适应分辨率缩放（DRS）离散阶梯（由高到低）。
pub const ADAPTIVE_RESOLUTION_STEPS: [f32; 3] = [1.0, 0.75, 0.50];

/// 判定单帧超预算的倍率阈值（`frame_ms > budget_ms * 1.25`）。
pub const ADAPTIVE_DEGRADE_BUDGET_RATIO: f32 = 1.25;

/// 判定单帧低负载恢复的倍率阈值（`frame_ms < budget_ms * 0.80`）。
pub const ADAPTIVE_RECOVER_BUDGET_RATIO: f32 = 0.80;

/// 3D 视口稳帧自适应分辨率缩放（DRS）策略配置。
///
/// 仅在持续渲染态（活跃拖拽、惯性滑行、自动转台）下生效；稳帧态锁定 `base_render_scale` 绝不降采。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveResolutionConfig {
    /// 是否启用自适应分辨率缩放（默认 `true`）。
    pub enabled: bool,
    /// 允许降采到的最低渲染缩放下限（钳制至 `[0.25, 1.0]`，默认 `0.50`）。
    pub min_scale: f32,
    /// 连续超预算帧数达到该阈值后降一档（默认 `5`）。
    pub degrade_frame_threshold: u32,
    /// 连续低负载帧数达到该阈值且满足确定性冷却时长后升一档（默认 `12`）。
    pub recover_frame_threshold: u32,
    /// 升档前需累计的确定性冷却时长（秒，默认 `0.6`）。
    pub cooldown_secs: f32,
}

impl Default for AdaptiveResolutionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_scale: 0.50,
            degrade_frame_threshold: 5,
            recover_frame_threshold: 12,
            cooldown_secs: 0.6,
        }
    }
}

impl AdaptiveResolutionConfig {
    /// 启用或禁用自适应分辨率缩放。
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// 设置允许降采的最低渲染缩放下限（钳制至 `[0.25, 1.0]`）。
    #[must_use]
    pub fn with_min_scale(mut self, min_scale: f32) -> Self {
        self.min_scale = clamp_render_scale(min_scale);
        self
    }

    /// 设置触发降档所需的连续超预算帧数阈值（至少为 `1`）。
    #[must_use]
    pub fn with_degrade_frame_threshold(mut self, frames: u32) -> Self {
        self.degrade_frame_threshold = frames.max(1);
        self
    }

    /// 设置触发升档所需的连续低负载帧数阈值（至少为 `1`）。
    #[must_use]
    pub fn with_recover_frame_threshold(mut self, frames: u32) -> Self {
        self.recover_frame_threshold = frames.max(1);
        self
    }

    /// 设置升档前的确定性冷却时长（秒；非有限或负值回退至 `0.6`）。
    #[must_use]
    pub fn with_cooldown_secs(mut self, cooldown_secs: f32) -> Self {
        self.cooldown_secs = if cooldown_secs.is_finite() && cooldown_secs >= 0.0 {
            cooldown_secs
        } else {
            0.6
        };
        self
    }
}

/// Navigation, sensitivity, adaptive resolution, and inertia configuration for a 3D viewport.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Viewport3DNavigationConfig {
    /// Pointer button and modifier mapping preset.
    pub preset: Viewport3DNavigationPreset,
    /// Orbit drag sensitivity multiplier (default `1.0`).
    pub orbit_sensitivity: f32,
    /// Pan drag sensitivity multiplier (default `1.0`).
    pub pan_sensitivity: f32,
    /// Zoom and dolly sensitivity multiplier (default `1.0`).
    pub zoom_sensitivity: f32,
    /// Invert vertical orbit axis when `true` (default `false`).
    pub invert_y: bool,
    /// 持续渲染态下的稳帧自适应分辨率缩放（DRS）策略配置。
    pub adaptive_resolution: AdaptiveResolutionConfig,
    /// Enable post-drag orbit inertia damping when reduced motion is disabled (default `true`).
    pub inertia_enabled: bool,
    /// Exponential damping rate (1/s) for orbit inertia decay (default `8.0`).
    pub inertia_damping: f32,
}

impl Default for Viewport3DNavigationConfig {
    fn default() -> Self {
        Self {
            preset: Viewport3DNavigationPreset::Standard,
            orbit_sensitivity: 1.0,
            pan_sensitivity: 1.0,
            zoom_sensitivity: 1.0,
            invert_y: false,
            adaptive_resolution: AdaptiveResolutionConfig::default(),
            inertia_enabled: true,
            inertia_damping: 8.0,
        }
    }
}

#[inline]
fn sanitize_positive(value: f32, fallback: f32) -> f32 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        fallback
    }
}

impl Viewport3DNavigationConfig {
    /// Sets the pointer navigation preset.
    #[must_use]
    pub const fn with_preset(mut self, preset: Viewport3DNavigationPreset) -> Self {
        self.preset = preset;
        self
    }

    /// 切换键鼠导航预设但显式保留用户自定义灵敏度、反转 Y、惯性与动态分辨率参数（避免 BG-06 静默覆盖）。
    #[must_use]
    pub const fn with_preset_preserving_preferences(
        mut self,
        preset: Viewport3DNavigationPreset,
    ) -> Self {
        self.preset = preset;
        self
    }

    /// Sets the orbit sensitivity multiplier (non-positive or non-finite values fall back to `1.0`).
    #[must_use]
    pub fn with_orbit_sensitivity(mut self, sensitivity: f32) -> Self {
        self.orbit_sensitivity = sanitize_positive(sensitivity, 1.0);
        self
    }

    /// Sets the pan sensitivity multiplier (non-positive or non-finite values fall back to `1.0`).
    #[must_use]
    pub fn with_pan_sensitivity(mut self, sensitivity: f32) -> Self {
        self.pan_sensitivity = sanitize_positive(sensitivity, 1.0);
        self
    }

    /// Sets the zoom sensitivity multiplier (non-positive or non-finite values fall back to `1.0`).
    #[must_use]
    pub fn with_zoom_sensitivity(mut self, sensitivity: f32) -> Self {
        self.zoom_sensitivity = sanitize_positive(sensitivity, 1.0);
        self
    }

    /// Enables or disables vertical orbit axis inversion.
    #[must_use]
    pub const fn with_invert_y(mut self, invert_y: bool) -> Self {
        self.invert_y = invert_y;
        self
    }

    /// 设置稳帧自适应分辨率缩放（DRS）配置。
    #[must_use]
    pub const fn with_adaptive_resolution(mut self, config: AdaptiveResolutionConfig) -> Self {
        self.adaptive_resolution = config;
        self
    }

    /// Enables or disables post-drag orbit inertia damping.
    #[must_use]
    pub const fn with_inertia_enabled(mut self, enabled: bool) -> Self {
        self.inertia_enabled = enabled;
        self
    }

    /// Sets the exponential inertia damping rate in 1/s (non-positive or non-finite falls back to `8.0`).
    #[must_use]
    pub fn with_inertia_damping(mut self, damping: f32) -> Self {
        self.inertia_damping = sanitize_positive(damping, 8.0);
        self
    }

    /// Resolves the active drag mode for the given pointer button and modifier state.
    #[must_use]
    pub const fn resolve_drag_mode(
        self,
        button: PointerButton,
        shift: bool,
        ctrl: bool,
        alt: bool,
    ) -> Option<Viewport3DDragMode> {
        match self.preset {
            Viewport3DNavigationPreset::Standard => match button {
                PointerButton::Left if shift => Some(Viewport3DDragMode::Pan),
                PointerButton::Left => Some(Viewport3DDragMode::Orbit),
                PointerButton::Right | PointerButton::Middle => Some(Viewport3DDragMode::Pan),
                PointerButton::Back | PointerButton::Forward => None,
            },
            Viewport3DNavigationPreset::Blender => match button {
                PointerButton::Middle if ctrl => Some(Viewport3DDragMode::Zoom),
                PointerButton::Middle if shift => Some(Viewport3DDragMode::Pan),
                PointerButton::Middle => Some(Viewport3DDragMode::Orbit),
                PointerButton::Left
                | PointerButton::Right
                | PointerButton::Back
                | PointerButton::Forward => None,
            },
            Viewport3DNavigationPreset::Maya => match button {
                PointerButton::Left if alt => Some(Viewport3DDragMode::Orbit),
                PointerButton::Middle if alt => Some(Viewport3DDragMode::Pan),
                PointerButton::Right if alt => Some(Viewport3DDragMode::Zoom),
                PointerButton::Left
                | PointerButton::Middle
                | PointerButton::Right
                | PointerButton::Back
                | PointerButton::Forward => None,
            },
        }
    }
}

/// Active pointer drag mode for a 3D viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Viewport3DDragMode {
    /// Orbit camera rotation drag.
    Orbit,
    /// Camera target pan drag.
    Pan,
    /// Camera dolly / zoom drag.
    Zoom,
}

/// Unified 3D viewport interaction and control event dispatched via `AppEvent::Viewport3D`.
#[derive(Debug, Clone, PartialEq)]
pub enum Viewport3DEvent {
    /// Pointer or wheel navigation gesture delta.
    Gesture(Viewport3DGesture),
    /// Pointer drag started on the viewport surface.
    DragStart { mode: Viewport3DDragMode },
    /// Pointer drag ended or capture was lost.
    DragEnd,
    /// Focus the camera on the active scene bounding box.
    FocusBounds,
    /// Reset the camera to its default pose.
    ResetCamera,
    /// Toggle between perspective and orthographic projection.
    ToggleProjection,
    /// Explicitly set the camera projection mode.
    SetProjection(ProjectionMode),
    /// Snap or smoothly transition to one of the 6 axis-aligned view presets.
    SnapPreset(ViewPreset),
    /// Set the mesh shading mode.
    SetShadingMode(DebugShadingMode),
    /// Toggle ground reference grid visibility.
    ToggleGrid,
    /// Explicitly set ground reference grid visibility.
    SetShowGrid(bool),
    /// Toggle AABB wireframe visibility.
    ToggleAabb,
    /// Explicitly set AABB wireframe visibility.
    SetShowAabb(bool),
    /// Toggle automatic turntable rotation.
    ToggleTurntable,
    /// Explicitly set automatic turntable rotation.
    SetTurntable(bool),
    /// Set the world up-axis convention (`YUp` or `ZUp`).
    SetUpAxis(UpAxis),
    /// Directly set camera spherical pose, target, and vertical FOV.
    SetCameraPose {
        yaw: f32,
        pitch: f32,
        distance: f32,
        target: [f32; 3],
        fov_y_rad: f32,
    },
    /// Set the world-space key light direction.
    SetKeyLightDir([f32; 3]),
    /// Set GGX surface roughness in `[0.04, 1.0]`.
    SetRoughness(f32),
    /// Set GGX surface metallic factor in `[0.0, 1.0]`.
    SetMetallic(f32),
    /// Set wireframe RGBA color.
    SetWireframeColor([f32; 4]),
    /// Set wireframe opacity multiplier in `[0.0, 1.0]`.
    SetWireframeOpacity(f32),
    /// 设置主方向光强度倍率。
    SetKeyLightIntensity(f32),
    /// 设置主方向光线性 RGB 颜色。
    SetKeyLightColor([f32; 3]),
    /// 设置 HDR 曝光系数。
    SetExposure(f32),
    /// 设置 IBL 环境光强度倍率。
    SetEnvironmentIntensity(f32),
    /// 设置 IBL 环境光绕世界上轴旋转角度（弧度）。
    SetEnvironmentRotation(f32),
    /// 绑定或清空单槽 `MatCap` 纹理逻辑 ID。
    SetMatCapTextureId(Option<u32>),
    /// 设置轨道相机的近/远裁剪面计算模式（`Auto` 或 `Manual`）。
    SetClipMode(ClipPlaneMode),
    /// 切换相机检视器面板的展开/折叠状态。
    ToggleCameraInspector,
    /// 设置画质档位对应的基准渲染缩放倍率（DRS 阶梯上限与静止恢复目标）。
    SetBaseRenderScale(f32),
    /// Replace the viewport navigation configuration.
    SetNavigationConfig(Viewport3DNavigationConfig),
    /// 清除粗糙度调试覆盖，回退至资产原生粗糙度属性。
    ClearRoughnessOverride,
    /// 清除金属度调试覆盖，回退至资产原生金属度属性。
    ClearMetallicOverride,
    /// 将主光方向、光强、光色、曝光与环境光参数重置为默认值。
    ResetLighting,
    /// 将粗糙度/金属度覆盖与线框颜色/透明度重置为默认值。
    ResetMaterialOverrides,
    /// 撤销最近一次可逆视口状态变更。
    Undo,
    /// 重做最近一次被撤销的视口状态变更。
    Redo,
    /// 取消当前正在进行的连续拖曳/编辑手势并回滚至操作前快照（不污染撤销栈）。
    CancelActiveEdit,
}

/// 导航与高级视口参数的可本地化标签集合（默认英文，供上层 7 语言词条注入）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Viewport3DNavigationLabels<'a> {
    /// `Standard` 导航预设名称。
    pub preset_standard: &'a str,
    /// `Blender` 导航预设名称。
    pub preset_blender: &'a str,
    /// `Maya` 导航预设名称。
    pub preset_maya: &'a str,
    /// 轨道旋转灵敏度标签。
    pub orbit_sensitivity: &'a str,
    /// 平移灵敏度标签。
    pub pan_sensitivity: &'a str,
    /// 缩放灵敏度标签。
    pub zoom_sensitivity: &'a str,
    /// 反转 Y 轴开关标签。
    pub invert_y: &'a str,
    /// 惯性开关标签。
    pub inertia_enabled: &'a str,
    /// 惯性阻尼系数标签。
    pub inertia_damping: &'a str,
    /// 动态分辨率缩放开关标签。
    pub drs_enabled: &'a str,
    /// 动态分辨率下限标签。
    pub drs_min_scale: &'a str,
    /// 基准渲染缩放标签。
    pub base_render_scale: &'a str,
    /// 非受光着色模式下阴影开关禁用原因提示。
    pub shadow_disabled_reason: &'a str,
    /// 输入聚焦时快捷键暂停提示文案。
    pub shortcuts_paused_hint: &'a str,
}

impl Default for Viewport3DNavigationLabels<'static> {
    fn default() -> Self {
        Self {
            preset_standard: "Standard",
            preset_blender: "Blender",
            preset_maya: "Maya",
            orbit_sensitivity: "Orbit Sensitivity",
            pan_sensitivity: "Pan Sensitivity",
            zoom_sensitivity: "Zoom Sensitivity",
            invert_y: "Invert Y",
            inertia_enabled: "Inertia",
            inertia_damping: "Damping",
            drs_enabled: "Dynamic Resolution",
            drs_min_scale: "Min Scale",
            base_render_scale: "Render Scale",
            shadow_disabled_reason: "Shadows only take effect in lit shading modes.",
            shortcuts_paused_hint: "Input focused - shortcuts paused",
        }
    }
}

/// 阴影开关在当前调试着色模式下的可用性及禁用原因契约。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShadowToggleAvailability<'a> {
    /// 当前着色模式下阴影开关是否应保持可交互。
    pub enabled: bool,
    /// 禁用态的说明文案（仅在 `enabled == false` 时为 `Some`）。
    pub disabled_reason: Option<&'a str>,
}

/// 返回指定 [`DebugShadingMode`] 是否参与实时光照与阴影计算。
#[must_use]
pub const fn shading_mode_uses_shadows(mode: DebugShadingMode) -> bool {
    matches!(
        mode,
        DebugShadingMode::SolidLit
            | DebugShadingMode::SolidWithWireframe
            | DebugShadingMode::Faceted
    )
}

/// 使用默认英文原因文案计算阴影开关在当前着色模式下的可用性。
#[must_use]
pub const fn shadow_toggle_availability(
    mode: DebugShadingMode,
) -> ShadowToggleAvailability<'static> {
    shadow_toggle_availability_with_reason(mode, "Shadows only take effect in lit shading modes.")
}

/// 使用可本地化原因文案计算阴影开关在当前着色模式下的可用性。
#[must_use]
pub const fn shadow_toggle_availability_with_reason(
    mode: DebugShadingMode,
    reason: &str,
) -> ShadowToggleAvailability<'_> {
    if shading_mode_uses_shadows(mode) {
        ShadowToggleAvailability {
            enabled: true,
            disabled_reason: None,
        }
    } else {
        ShadowToggleAvailability {
            enabled: false,
            disabled_reason: Some(reason),
        }
    }
}

/// Active pointer drag capture state.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ActiveDrag {
    viewport_id: ViewportId,
    button: PointerButton,
    mode: Viewport3DDragMode,
    last_pos: Vec2,
}

/// 有效 HiDPI 缩放因子安全下限（防止极小正值引发除法溢出）。
const MIN_DPI_SCALE: f32 = 0.125;

/// 有效 HiDPI 缩放因子安全上限（防止极端值导致增量下溢失效）。
const MAX_DPI_SCALE: f32 = 64.0;

/// 单次指针/滚轮手势归一化增量安全上限（逻辑像素），防止极大有限位移引发浮点溢出。
const MAX_NORMALIZED_GESTURE_DELTA: f32 = 100_000.0;

/// Normalizes `dpi_scale` to a safe positive finite value in `[0.125, 64.0]`, falling back to `1.0`.
#[inline]
pub(crate) fn normalize_dpi_scale(dpi_scale: f32) -> f32 {
    if dpi_scale.is_finite() && dpi_scale > 0.0 {
        dpi_scale.clamp(MIN_DPI_SCALE, MAX_DPI_SCALE)
    } else {
        1.0
    }
}

#[inline]
pub(crate) fn normalize_zero(value: f32) -> f32 {
    if value == 0.0 { 0.0 } else { value }
}

#[inline]
fn sanitize_finite_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        normalize_zero(value)
    } else {
        normalize_zero(fallback)
    }
}

/// 3D viewport pointer capture and gesture delta tracker.
#[derive(Debug, Clone, Default)]
pub struct Viewport3DPointerTracker {
    active: Option<ActiveDrag>,
    config: Viewport3DNavigationConfig,
}

impl Viewport3DPointerTracker {
    /// Creates an idle pointer tracker using the default [`Viewport3DNavigationConfig`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an idle pointer tracker configured with the given navigation config.
    #[must_use]
    pub fn with_config(config: Viewport3DNavigationConfig) -> Self {
        Self {
            active: None,
            config,
        }
    }

    /// Returns the active navigation configuration.
    #[must_use]
    pub const fn config(&self) -> Viewport3DNavigationConfig {
        self.config
    }

    /// Updates the active navigation configuration.
    pub fn set_config(&mut self, config: Viewport3DNavigationConfig) {
        self.config = config;
    }

    /// Handles a pointer-down event using full modifier state and the configured navigation preset.
    ///
    /// Returns the started [`Viewport3DDragMode`] if the button/modifier combination maps to an action.
    pub fn on_pointer_down_with_modifiers(
        &mut self,
        viewport_id: ViewportId,
        button: PointerButton,
        shift: bool,
        ctrl: bool,
        alt: bool,
        pos: Vec2,
    ) -> Option<Viewport3DDragMode> {
        if !pos.x.is_finite() || !pos.y.is_finite() {
            return None;
        }
        let mode = self.config.resolve_drag_mode(button, shift, ctrl, alt)?;
        self.active = Some(ActiveDrag {
            viewport_id,
            button,
            mode,
            last_pos: pos,
        });
        Some(mode)
    }

    /// Handles a pointer-down event (backwards-compatible shorthand forwarding `shift_held`).
    pub fn on_pointer_down(
        &mut self,
        viewport_id: ViewportId,
        button: PointerButton,
        shift_held: bool,
        pos: Vec2,
    ) -> bool {
        self.on_pointer_down_with_modifiers(viewport_id, button, shift_held, false, false, pos)
            .is_some()
    }

    /// Handles a pointer-move event, normalizing deltas by `dpi_scale` and applying sensitivity / `invert_y`.
    ///
    /// Returns `None` when not capturing, when the delta is zero, or when coordinates are non-finite.
    pub fn on_pointer_move(&mut self, pos: Vec2, dpi_scale: f32) -> Option<Viewport3DGestureEvent> {
        if !pos.x.is_finite() || !pos.y.is_finite() {
            return None;
        }
        let active = self.active.as_mut()?;
        if !active.last_pos.x.is_finite() || !active.last_pos.y.is_finite() {
            active.last_pos = pos;
            return None;
        }
        let scale = f64::from(normalize_dpi_scale(dpi_scale));
        let limit = f64::from(MAX_NORMALIZED_GESTURE_DELTA);
        let dx = ((f64::from(pos.x) - f64::from(active.last_pos.x)) / scale).clamp(-limit, limit);
        let dy = ((f64::from(pos.y) - f64::from(active.last_pos.y)) / scale).clamp(-limit, limit);
        active.last_pos = pos;
        if !dx.is_finite() || !dy.is_finite() || (dx == 0.0 && dy == 0.0) {
            return None;
        }
        let gesture = match active.mode {
            Viewport3DDragMode::Orbit => {
                let sens = f64::from(sanitize_positive(self.config.orbit_sensitivity, 1.0));
                let vertical = if self.config.invert_y { -dy } else { dy };
                let out_dx = (dx * sens).clamp(-limit, limit) as f32;
                let out_dy = (vertical * sens).clamp(-limit, limit) as f32;
                if !out_dx.is_finite() || !out_dy.is_finite() || (out_dx == 0.0 && out_dy == 0.0) {
                    return None;
                }
                Viewport3DGesture::OrbitDelta {
                    dx: normalize_zero(out_dx),
                    dy: normalize_zero(out_dy),
                }
            }
            Viewport3DDragMode::Pan => {
                let sens = f64::from(sanitize_positive(self.config.pan_sensitivity, 1.0));
                let out_dx = (dx * sens).clamp(-limit, limit) as f32;
                let out_dy = (dy * sens).clamp(-limit, limit) as f32;
                if !out_dx.is_finite() || !out_dy.is_finite() || (out_dx == 0.0 && out_dy == 0.0) {
                    return None;
                }
                Viewport3DGesture::PanDelta {
                    dx: normalize_zero(out_dx),
                    dy: normalize_zero(out_dy),
                }
            }
            Viewport3DDragMode::Zoom => {
                let sens = f64::from(sanitize_positive(self.config.zoom_sensitivity, 1.0));
                let delta = (dy * sens).clamp(-limit, limit) as f32;
                if !delta.is_finite() || delta == 0.0 {
                    return None;
                }
                Viewport3DGesture::ZoomDelta {
                    delta: normalize_zero(delta),
                }
            }
        };
        Some(Viewport3DGestureEvent {
            viewport_id: active.viewport_id,
            gesture,
        })
    }

    /// Handles a pointer-up event, releasing capture only if `button` matches the captured button.
    pub fn on_pointer_up(&mut self, button: PointerButton) -> bool {
        if self.active.is_some_and(|drag| drag.button == button) {
            self.active = None;
            true
        } else {
            false
        }
    }

    /// Clears active drag state when pointer capture is interrupted.
    pub fn on_capture_lost(&mut self) {
        self.active = None;
    }

    /// Normalizes a vertical wheel delta into [`Viewport3DGesture::ZoomDelta`] using default sensitivity.
    #[must_use]
    pub fn on_wheel(
        viewport_id: ViewportId,
        delta_y: f32,
        dpi_scale: f32,
    ) -> Option<Viewport3DGestureEvent> {
        Self::on_wheel_with_config(
            viewport_id,
            delta_y,
            dpi_scale,
            Viewport3DNavigationConfig::default(),
        )
    }

    /// Normalizes a vertical wheel delta into [`Viewport3DGesture::ZoomDelta`] applying `config.zoom_sensitivity`.
    #[must_use]
    pub fn on_wheel_with_config(
        viewport_id: ViewportId,
        delta_y: f32,
        dpi_scale: f32,
        config: Viewport3DNavigationConfig,
    ) -> Option<Viewport3DGestureEvent> {
        if !delta_y.is_finite() || delta_y == 0.0 {
            return None;
        }
        let scale = f64::from(normalize_dpi_scale(dpi_scale));
        let sens = f64::from(sanitize_positive(config.zoom_sensitivity, 1.0));
        let limit = f64::from(MAX_NORMALIZED_GESTURE_DELTA);
        let delta = ((f64::from(delta_y) / scale) * sens).clamp(-limit, limit) as f32;
        if !delta.is_finite() || delta == 0.0 {
            return None;
        }
        Some(Viewport3DGestureEvent {
            viewport_id,
            gesture: Viewport3DGesture::ZoomDelta {
                delta: normalize_zero(delta),
            },
        })
    }

    /// Returns the currently captured viewport identifier, if any.
    #[must_use]
    pub fn active_viewport(&self) -> Option<ViewportId> {
        self.active.map(|drag| drag.viewport_id)
    }

    /// 返回当前捕获拖拽所绑定的鼠标按键（若无活跃拖拽则为 `None`）。
    #[must_use]
    pub fn active_button(&self) -> Option<PointerButton> {
        self.active.map(|drag| drag.button)
    }

    /// Returns the currently active drag mode, if any.
    #[must_use]
    pub fn active_mode(&self) -> Option<Viewport3DDragMode> {
        self.active.map(|drag| drag.mode)
    }

    /// Returns the currently active drag mode, if any (alias of [`Self::active_mode`]).
    #[must_use]
    pub fn active_drag_mode(&self) -> Option<Viewport3DDragMode> {
        self.active_mode()
    }
}

/// Anchor edge or corner for built-in HUD decorations hosted inside a [`Viewport3DDesc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Viewport3DHudAnchor {
    /// Top-left corner of the viewport.
    #[default]
    TopLeft,
    /// Top-center edge of the viewport.
    TopCenter,
    /// Top-right corner of the viewport.
    TopRight,
    /// Bottom-left corner of the viewport.
    BottomLeft,
    /// Bottom-center edge of the viewport.
    BottomCenter,
    /// Bottom-right corner of the viewport.
    BottomRight,
}

/// Computes an anchored HUD rectangle inside `host_rect` with uniform inset `margin`.
#[must_use]
pub(crate) fn anchor_hud_rect(
    host_rect: Rect,
    size: Vec2,
    anchor: Viewport3DHudAnchor,
    margin: f32,
) -> Rect {
    let ox = sanitize_finite_or(host_rect.origin.x, 0.0);
    let oy = sanitize_finite_or(host_rect.origin.y, 0.0);
    let host_w = if host_rect.size.x.is_finite() && host_rect.size.x > 0.0 {
        host_rect.size.x
    } else {
        0.0
    };
    let host_h = if host_rect.size.y.is_finite() && host_rect.size.y > 0.0 {
        host_rect.size.y
    } else {
        0.0
    };
    let safe_margin = if margin.is_finite() && margin >= 0.0 {
        margin
    } else {
        0.0
    };
    let req_w = if size.x.is_finite() && size.x > 0.0 {
        size.x
    } else {
        0.0
    };
    let req_h = if size.y.is_finite() && size.y > 0.0 {
        size.y
    } else {
        0.0
    };
    let eff_margin_x = safe_margin.min(host_w * 0.5);
    let eff_margin_y = safe_margin.min(host_h * 0.5);
    let avail_w = (host_w - eff_margin_x * 2.0).max(0.0);
    let avail_h = (host_h - eff_margin_y * 2.0).max(0.0);
    let w = normalize_zero(sanitize_finite_or(req_w.min(avail_w), 0.0).max(0.0));
    let h = normalize_zero(sanitize_finite_or(req_h.min(avail_h), 0.0).max(0.0));
    let x = match anchor {
        Viewport3DHudAnchor::TopLeft | Viewport3DHudAnchor::BottomLeft => ox + eff_margin_x,
        Viewport3DHudAnchor::TopCenter | Viewport3DHudAnchor::BottomCenter => {
            ox + (host_w - w) * 0.5
        }
        Viewport3DHudAnchor::TopRight | Viewport3DHudAnchor::BottomRight => {
            ox + host_w - eff_margin_x - w
        }
    };
    let y = match anchor {
        Viewport3DHudAnchor::TopLeft
        | Viewport3DHudAnchor::TopCenter
        | Viewport3DHudAnchor::TopRight => oy + eff_margin_y,
        Viewport3DHudAnchor::BottomLeft
        | Viewport3DHudAnchor::BottomCenter
        | Viewport3DHudAnchor::BottomRight => oy + host_h - eff_margin_y - h,
    };
    Rect::new(
        normalize_zero(sanitize_finite_or(x, 0.0)),
        normalize_zero(sanitize_finite_or(y, 0.0)),
        w,
        h,
    )
}

/// Declarative slot configuration for built-in HUD decorations hosted on a single `Viewport3D`.
///
/// Reserves corner and edge anchors for companion HUD widgets (`Viewport3DToolbar`,
/// `Viewport3DStatsOverlay`, `Viewport3DScaleBar`) alongside the built-in orientation gizmo.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Viewport3DHudConfig {
    /// Whether the built-in toolbar slot is enabled.
    pub show_toolbar: bool,
    /// Anchor position for the toolbar slot (default `TopLeft`).
    pub toolbar_anchor: Viewport3DHudAnchor,
    /// Whether the built-in statistics overlay slot is enabled.
    pub show_stats: bool,
    /// Anchor position for the statistics overlay slot (default `BottomLeft`).
    pub stats_anchor: Viewport3DHudAnchor,
    /// Whether the built-in world-space scale bar slot is enabled.
    pub show_scale_bar: bool,
    /// Anchor position for the scale bar slot (default `BottomRight`).
    pub scale_bar_anchor: Viewport3DHudAnchor,
    /// Uniform inset margin in logical pixels from the viewport edges (default `12.0`).
    pub margin: f32,
}

impl Default for Viewport3DHudConfig {
    fn default() -> Self {
        Self {
            show_toolbar: false,
            toolbar_anchor: Viewport3DHudAnchor::TopLeft,
            show_stats: false,
            stats_anchor: Viewport3DHudAnchor::BottomLeft,
            show_scale_bar: false,
            scale_bar_anchor: Viewport3DHudAnchor::BottomRight,
            margin: 12.0,
        }
    }
}

impl Viewport3DHudConfig {
    /// Enables or disables the built-in toolbar slot at the specified anchor.
    #[must_use]
    pub const fn with_toolbar(mut self, enabled: bool, anchor: Viewport3DHudAnchor) -> Self {
        self.show_toolbar = enabled;
        self.toolbar_anchor = anchor;
        self
    }

    /// Enables or disables the built-in statistics overlay slot at the specified anchor.
    #[must_use]
    pub const fn with_stats(mut self, enabled: bool, anchor: Viewport3DHudAnchor) -> Self {
        self.show_stats = enabled;
        self.stats_anchor = anchor;
        self
    }

    /// Enables or disables the built-in scale bar slot at the specified anchor.
    #[must_use]
    pub const fn with_scale_bar(mut self, enabled: bool, anchor: Viewport3DHudAnchor) -> Self {
        self.show_scale_bar = enabled;
        self.scale_bar_anchor = anchor;
        self
    }

    /// Sets the uniform HUD inset margin in logical pixels (non-negative finite values).
    #[must_use]
    pub fn with_margin(mut self, margin: f32) -> Self {
        self.margin = if margin.is_finite() && margin >= 0.0 {
            margin
        } else {
            12.0
        };
        self
    }
}

/// 3D viewport widget descriptor.
#[derive(Debug, Clone, PartialEq)]
pub struct Viewport3DDesc<'a> {
    /// Unique viewport identifier linking offscreen render targets and camera gestures.
    pub viewport_id: ViewportId,
    /// Preferred layout size in logical pixels.
    pub size: Vec2,
    /// Per-corner border radii: top-left, top-right, bottom-right, bottom-left.
    pub radius: [f32; 4],
    /// Outer border stroke width in logical pixels.
    pub border_width: f32,
    /// Idle border color token.
    pub border_color: Token,
    /// Texture tint token; [`Token::NONE`] preserves original texel colors.
    pub tint: Token,
    /// Overall opacity in `0.0..=1.0`.
    pub opacity: f32,
    /// Offscreen render resolution scale factor.
    pub render_scale: f32,
    /// Placeholder surface fill token when no texture slot is bound.
    pub placeholder_color: Token,
    /// Optional external texture handle used as a no-GPU fallback frame.
    pub fallback_external_texture: Option<u64>,
    /// Bound Bindless texture slot index; renders placeholder when `None`.
    pub texture_slot: Option<u32>,
    /// Whether pointer gestures and hover feedback are enabled.
    pub interactive: bool,
    /// Accessible alternative description text.
    pub alt: &'a str,
    /// Base draw order key.
    pub z: u16,
    /// Optional built-in 6-axis orientation gizmo rendered on the same container above the 3D surface.
    pub gizmo: Option<OrientationGizmo3DDesc<'a>>,
    /// Optional built-in floating toolbar HUD slot rendered above the 3D surface.
    pub toolbar: Option<Viewport3DToolbarDesc<'a>>,
    /// Optional built-in corner statistics overlay HUD slot rendered above the 3D surface.
    pub stats_overlay: Option<Viewport3DStatsOverlayDesc<'a>>,
    /// Optional built-in world-space scale bar HUD slot rendered above the 3D surface.
    pub scale_bar: Option<Viewport3DScaleBarDesc<'a>>,
    /// Declarative built-in HUD slot anchors and visibility flags.
    pub hud: Viewport3DHudConfig,
}

impl Default for Viewport3DDesc<'_> {
    fn default() -> Self {
        Self::new(ViewportId::new(1))
    }
}

impl<'a> Viewport3DDesc<'a> {
    /// 使用默认视觉参数创建指定 [`ViewportId`] 的 3D 视口描述符。
    #[must_use]
    pub fn new(viewport_id: ViewportId) -> Self {
        Self {
            viewport_id,
            size: Vec2::new(320.0, 200.0),
            radius: [VIEWPORT_3D_RADIUS; 4],
            border_width: 1.0,
            border_color: Token::OUTLINE,
            tint: Token::NONE,
            opacity: 1.0,
            render_scale: 1.0,
            placeholder_color: Token::SURFACE_SUNKEN,
            fallback_external_texture: None,
            texture_slot: None,
            interactive: true,
            alt: "",
            z: VIEWPORT_3D_DEFAULT_Z,
            gizmo: None,
            toolbar: None,
            stats_overlay: None,
            scale_bar: None,
            hud: Viewport3DHudConfig::default(),
        }
    }

    /// 设置期望视口尺寸。
    #[must_use]
    pub fn with_size(mut self, size: Vec2) -> Self {
        self.size = size;
        self
    }

    /// 设置四角圆角半径。
    #[must_use]
    pub fn with_radius(mut self, radius: [f32; 4]) -> Self {
        self.radius = radius;
        self
    }

    /// 设置边框宽度与颜色令牌。
    #[must_use]
    pub fn with_border(mut self, width: f32, color: Token) -> Self {
        self.border_width = width;
        self.border_color = color;
        self
    }

    /// 设置纹理着色令牌。
    #[must_use]
    pub fn with_tint(mut self, tint: Token) -> Self {
        self.tint = tint;
        self
    }

    /// 设置不透明度（钳制到 `0.0..=1.0`）。
    #[must_use]
    pub fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = if opacity.is_finite() {
            opacity.clamp(0.0, 1.0)
        } else {
            1.0
        };
        self
    }

    /// 设置离屏渲染缩放倍率（经 [`clamp_render_scale`] 钳制）。
    #[must_use]
    pub fn with_render_scale(mut self, render_scale: f32) -> Self {
        self.render_scale = clamp_render_scale(render_scale);
        self
    }

    /// 设置未绑定纹理时的占位背景颜色令牌。
    #[must_use]
    pub fn with_placeholder_color(mut self, color: Token) -> Self {
        self.placeholder_color = color;
        self
    }

    /// 设置可选外部纹理句柄回退值。
    #[must_use]
    pub fn with_fallback_external_texture(mut self, texture: Option<u64>) -> Self {
        self.fallback_external_texture = texture;
        self
    }

    /// 绑定无绑定纹理表槽位索引。
    #[must_use]
    pub fn with_texture_slot(mut self, slot: Option<u32>) -> Self {
        self.texture_slot = slot;
        self
    }

    /// 设置是否开启指针交互与悬停反馈。
    #[must_use]
    pub fn with_interactive(mut self, interactive: bool) -> Self {
        self.interactive = interactive;
        self
    }

    /// 设置无障碍替代描述文本。
    #[must_use]
    pub fn with_alt(mut self, alt: &'a str) -> Self {
        self.alt = alt;
        self
    }

    /// Sets the base draw order key.
    #[must_use]
    pub fn with_z(mut self, z: u16) -> Self {
        self.z = z;
        self
    }

    /// Attaches a built-in [`OrientationGizmo3DDesc`] synchronized with `camera`.
    #[must_use]
    pub fn with_gizmo(mut self, camera: OrbitCamera) -> Self {
        self.gizmo = Some(OrientationGizmo3DDesc::new(camera));
        self
    }

    /// Attaches a custom-configured built-in [`OrientationGizmo3DDesc`].
    #[must_use]
    pub fn with_gizmo_desc(mut self, gizmo: OrientationGizmo3DDesc<'a>) -> Self {
        self.gizmo = Some(gizmo);
        self
    }

    /// Detaches any built-in orientation gizmo from this viewport descriptor.
    #[must_use]
    pub fn without_gizmo(mut self) -> Self {
        self.gizmo = None;
        self
    }

    /// Attaches a built-in [`Viewport3DToolbarDesc`] to this viewport.
    #[must_use]
    pub fn with_toolbar(mut self, toolbar: Viewport3DToolbarDesc<'a>) -> Self {
        self.hud.show_toolbar = true;
        self.hud.toolbar_anchor = toolbar.anchor;
        self.toolbar = Some(toolbar);
        self
    }

    /// Detaches any built-in floating toolbar from this viewport.
    #[must_use]
    pub fn without_toolbar(mut self) -> Self {
        self.hud.show_toolbar = false;
        self.toolbar = None;
        self
    }

    /// Attaches a built-in [`Viewport3DStatsOverlayDesc`] to this viewport.
    #[must_use]
    pub fn with_stats_overlay(mut self, stats: Viewport3DStatsOverlayDesc<'a>) -> Self {
        self.hud.show_stats = true;
        self.hud.stats_anchor = stats.anchor;
        self.stats_overlay = Some(stats);
        self
    }

    /// Detaches any built-in statistics overlay from this viewport.
    #[must_use]
    pub fn without_stats_overlay(mut self) -> Self {
        self.hud.show_stats = false;
        self.stats_overlay = None;
        self
    }

    /// Attaches a built-in [`Viewport3DScaleBarDesc`] to this viewport.
    #[must_use]
    pub fn with_scale_bar(mut self, scale_bar: Viewport3DScaleBarDesc<'a>) -> Self {
        self.hud.show_scale_bar = true;
        self.hud.scale_bar_anchor = scale_bar.anchor;
        self.scale_bar = Some(scale_bar);
        self
    }

    /// Detaches any built-in scale bar from this viewport.
    #[must_use]
    pub fn without_scale_bar(mut self) -> Self {
        self.hud.show_scale_bar = false;
        self.scale_bar = None;
        self
    }

    /// 转换为领域无关的 [`CustomViewportDesc`]（可交互时自动抑制中键自动滚动并消费滚轮）。
    #[must_use]
    pub fn to_custom_viewport_desc(&self) -> CustomViewportDesc<'a> {
        CustomViewportDesc::new(self.viewport_id)
            .with_size(self.size)
            .with_radius(self.radius)
            .with_border(self.border_width, self.border_color)
            .with_tint(self.tint)
            .with_opacity(self.opacity)
            .with_render_scale(self.render_scale)
            .with_placeholder_color(self.placeholder_color)
            .with_interactive(self.interactive)
            .with_suppress_middle_auto_scroll(self.interactive)
            .with_consume_wheel(self.interactive)
            .with_alt(self.alt)
            .with_z(self.z)
            .with_texture_slot(self.texture_slot)
            .with_fallback_external_texture(self.fallback_external_texture)
    }

    pub const fn with_hud(mut self, hud: Viewport3DHudConfig) -> Self {
        self.hud = hud;
        self
    }
}

/// 发射 3D 视口控件的图元、命中区域与无障碍节点。
///
/// 退化矩形（宽高 `<= 0.0` 或包含非有限值）直接返回空输出；
/// 其余情形在全部 24 种 [`ControlState`] 组合下恒定输出 2 个图元：
/// 1. 绑定纹理图像或占位圆角背景；
/// 2. 响应悬停/按下/禁用状态的边框描边。
///
/// 键盘焦点框通过 `focus_visual`（[`FocusVisualSpec`]）声明式交由 Focus Adorner Pass 绘制。
#[must_use]
pub fn emit_viewport_3d(
    node: u64,
    rect: Rect,
    desc: &Viewport3DDesc<'_>,
    state: ControlState,
) -> WidgetOutput {
    emit_viewport_3d_with_shaper(node, rect, desc, state, |_, _, _| Vec::new())
}

/// 同屏内置 HUD 控件之间保持的最小安全间距（逻辑像素）。
const HUD_SLOT_MIN_GAP: f32 = 8.0;

#[inline]
fn hud_rect_is_visible(rect: Rect) -> bool {
    rect.origin.x.is_finite()
        && rect.origin.y.is_finite()
        && rect.size.x.is_finite()
        && rect.size.y.is_finite()
        && rect.size.x > 4.0
        && rect.size.y > 4.0
}

#[inline]
fn hud_rects_overlap(a: Rect, b: Rect) -> bool {
    a.origin.x < b.max().x
        && a.max().x > b.origin.x
        && a.origin.y < b.max().y
        && a.max().y > b.origin.y
}

#[inline]
fn rect_inside_host(inner: Rect, host: Rect) -> bool {
    const EPS: f32 = 1e-3;
    inner.origin.x >= host.origin.x - EPS
        && inner.origin.y >= host.origin.y - EPS
        && inner.max().x <= host.max().x + EPS
        && inner.max().y <= host.max().y + EPS
}

/// 在 `host_rect` 内为当前 HUD 槽位解析不与已占用矩形重叠的可用子宿主矩形。
///
/// 常规视口尺寸下若默认位置已无重叠则零开销直接返回原始 `host_rect`；
/// 在超窄/超矮等极端纵横比下按确定性方位裁切可用区域，若仍无法避免重叠则返回 `None`。
fn resolve_non_overlapping_hud_host<F>(
    host_rect: Rect,
    occupied: &[Rect],
    mut compute_rect: F,
) -> Option<(Rect, Rect)>
where
    F: FnMut(Rect) -> Rect,
{
    let initial = compute_rect(host_rect);
    if !hud_rect_is_visible(initial) || !rect_inside_host(initial, host_rect) {
        return None;
    }
    if occupied
        .iter()
        .all(|occ| !hud_rects_overlap(initial, *occ))
    {
        return Some((host_rect, initial));
    }

    // 针对所有冲突矩形按固定顺序（左、右、上、下）收缩可用子宿主区域。
    let mut regions = Vec::with_capacity(16);
    regions.push(host_rect);
    for occ in occupied {
        let mut next_regions = Vec::with_capacity(regions.len() * 2);
        for region in regions {
            if !hud_rects_overlap(region, *occ) {
                next_regions.push(region);
                continue;
            }
            let left_w = occ.origin.x - HUD_SLOT_MIN_GAP - region.origin.x;
            if left_w > 4.0 {
                next_regions.push(Rect::new(
                    normalize_zero(region.origin.x),
                    normalize_zero(region.origin.y),
                    normalize_zero(left_w),
                    normalize_zero(region.size.y),
                ));
            }
            let right_x = occ.max().x + HUD_SLOT_MIN_GAP;
            let right_w = region.max().x - right_x;
            if right_w > 4.0 {
                next_regions.push(Rect::new(
                    normalize_zero(right_x),
                    normalize_zero(region.origin.y),
                    normalize_zero(right_w),
                    normalize_zero(region.size.y),
                ));
            }
            let top_h = occ.origin.y - HUD_SLOT_MIN_GAP - region.origin.y;
            if top_h > 4.0 {
                next_regions.push(Rect::new(
                    normalize_zero(region.origin.x),
                    normalize_zero(region.origin.y),
                    normalize_zero(region.size.x),
                    normalize_zero(top_h),
                ));
            }
            let bottom_y = occ.max().y + HUD_SLOT_MIN_GAP;
            let bottom_h = region.max().y - bottom_y;
            if bottom_h > 4.0 {
                next_regions.push(Rect::new(
                    normalize_zero(region.origin.x),
                    normalize_zero(bottom_y),
                    normalize_zero(region.size.x),
                    normalize_zero(bottom_h),
                ));
            }
        }
        regions = next_regions;
        if regions.is_empty() {
            return None;
        }
    }

    let mut best: Option<(Rect, Rect, f32)> = None;
    for sub_host in regions {
        if !hud_rect_is_visible(sub_host) {
            continue;
        }
        let candidate = compute_rect(sub_host);
        if !hud_rect_is_visible(candidate) || !rect_inside_host(candidate, host_rect) {
            continue;
        }
        if occupied
            .iter()
            .any(|occ| hud_rects_overlap(candidate, *occ))
        {
            continue;
        }
        let area = candidate.size.x * candidate.size.y;
        if !area.is_finite() {
            continue;
        }
        let better = best.is_none_or(|(_, _, best_area)| area > best_area + 1e-3);
        if better {
            best = Some((sub_host, candidate, area));
        }
    }
    best.map(|(sub_host, candidate, _)| (sub_host, candidate))
}

fn merge_hud_output(
    primitives: &mut Vec<GpuPrimitiveInstance>,
    payloads: &mut Vec<GpuPayload>,
    sub_hits: &mut Vec<HitRegion>,
    surfaces: &mut Vec<unbound_widgets::SurfaceChrome>,
    overlays: &mut Vec<unbound_widgets::OverlaySurface>,
    hud_out: WidgetOutput,
) {
    let payload_offset = payloads.len() as u32;
    for mut prim in hud_out.primitives {
        if matches!(
            prim.prim_type(),
            PrimType::Curve | PrimType::Image | PrimType::Glyph | PrimType::GlyphColor
        ) {
            prim.extra_payload_idx = prim.extra_payload_idx.saturating_add(payload_offset);
        }
        primitives.push(prim);
    }
    payloads.extend(hud_out.payloads);
    sub_hits.extend(hud_out.sub_hits);
    surfaces.extend(hud_out.surfaces);
    overlays.extend(hud_out.overlays);
}

/// Emits the 3D viewport container and any attached built-in HUD slots using `shape` for HUD text.
#[must_use]
pub fn emit_viewport_3d_with_shaper<F>(
    node: u64,
    rect: Rect,
    desc: &Viewport3DDesc<'_>,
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
        && rect.size.x > 0.0
        && rect.size.y > 0.0;
    if !valid_rect {
        return WidgetOutput::default();
    }

    let opacity = if desc.opacity.is_finite() {
        desc.opacity.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let radius = desc
        .radius
        .map(|r| if r.is_finite() && r >= 0.0 { r } else { 0.0 });
    let border_width = if desc.border_width.is_finite() && desc.border_width >= 0.0 {
        desc.border_width
    } else {
        0.0
    };
    let z_content = desc.z;
    let z_border = desc.z.saturating_add(1);

    let mut primitives = Vec::with_capacity(2);
    let mut payloads = Vec::with_capacity(1);

    // 1. 内容层：已绑定纹理槽位时发射 `PrimType::Image`，否则发射占位圆角表面。
    if let Some(slot) = desc.texture_slot {
        let mut content = instance(
            rect,
            radius,
            desc.tint,
            Token::NONE,
            0.0,
            0.0,
            PrimType::Image,
            SubElement::Content,
            z_content,
        );
        content.border_token_or_tex = slot;
        content.extra_payload_idx = 0;
        content.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(z_content, opacity);
        primitives.push(content);
        payloads.push(GpuPayload {
            p0: [0.0, 0.0],
            p1: [1.0, 1.0],
            p2: [0.0, 0.0],
            line_width: 0.0,
            extra: 0,
            flags: 0,
            _reserved: [0; 3],
        });
    } else {
        let mut placeholder = instance(
            rect,
            radius,
            desc.placeholder_color,
            Token::NONE,
            0.0,
            0.0,
            PrimType::RoundedRect,
            SubElement::Background,
            z_content,
        );
        placeholder.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(z_content, opacity);
        primitives.push(placeholder);
        payloads.push(GpuPayload {
            p0: [0.0; 2],
            p1: [0.0; 2],
            p2: [0.0, 0.0],
            line_width: 0.0,
            extra: 0,
            flags: 0,
            _reserved: [0; 3],
        });
    }

    // 2. 边框层：交互启用时根据指针阶段切换令牌，保证悬停态可观测且图元数恒定。
    let border_token = if state.disabled {
        Token::CONTROL_DISABLED_BORDER
    } else if desc.interactive {
        match state.phase {
            PointerPhase::Hovered => Token::OUTLINE_STRONG,
            PointerPhase::Pressed => Token::ACCENT,
            PointerPhase::Idle => desc.border_color,
        }
    } else {
        desc.border_color
    };
    let mut border = instance(
        rect,
        radius,
        Token::NONE,
        border_token,
        border_width,
        0.0,
        PrimType::RoundedRect,
        SubElement::Border,
        z_border,
    );
    border.z_and_opacity = GpuPrimitiveInstance::pack_z_opacity(z_border, opacity);
    primitives.push(border);

    let hit = (desc.interactive && !state.disabled).then(|| {
        HitRegion::new(node, CONTROL_LAYER, u32::from(desc.z), rect)
            .with_shape(Shape::Rounded {
                radii: radius,
                corner_n: 2.0,
            })
            .with_cursor(CursorKind::Grab)
    });

    let mut sub_hits = Vec::new();
    let mut surfaces = Vec::new();
    let mut overlays = Vec::new();
    let mut occupied_hud: Vec<Rect> = Vec::with_capacity(4);
    let min_hud_z = desc.z.saturating_add(10);
    if let Some(gizmo) = &desc.gizmo {
        let mut gizmo_desc = gizmo.clone();
        if gizmo_desc.z < min_hud_z {
            gizmo_desc.z = min_hud_z;
        }
        if let Some((slot_host, gizmo_bounds)) =
            resolve_non_overlapping_hud_host(rect, &occupied_hud, |h| gizmo_desc.gizmo_rect(h))
        {
            let gizmo_out = emit_orientation_gizmo_3d(node, slot_host, &gizmo_desc, state);
            if !gizmo_out.primitives.is_empty() || !gizmo_out.surfaces.is_empty() {
                occupied_hud.push(gizmo_bounds);
            }
            merge_hud_output(
                &mut primitives,
                &mut payloads,
                &mut sub_hits,
                &mut surfaces,
                &mut overlays,
                gizmo_out,
            );
        }
    }
    if let Some(toolbar) = &desc.toolbar {
        let mut toolbar_desc = *toolbar;
        if toolbar_desc.z < min_hud_z {
            toolbar_desc.z = min_hud_z;
        }
        if let Some((slot_host, toolbar_bounds)) =
            resolve_non_overlapping_hud_host(rect, &occupied_hud, |h| toolbar_desc.toolbar_rect(h))
        {
            let toolbar_out = emit_viewport_3d_toolbar_with_shaper(
                node,
                slot_host,
                &toolbar_desc,
                state,
                &mut shape,
            );
            if !toolbar_out.primitives.is_empty() || !toolbar_out.surfaces.is_empty() {
                occupied_hud.push(toolbar_bounds);
            }
            merge_hud_output(
                &mut primitives,
                &mut payloads,
                &mut sub_hits,
                &mut surfaces,
                &mut overlays,
                toolbar_out,
            );
        }
    }
    if let Some(scale_bar) = &desc.scale_bar {
        let mut scale_desc = *scale_bar;
        if scale_desc.z < min_hud_z {
            scale_desc.z = min_hud_z;
        }
        if let Some((slot_host, scale_bounds)) =
            resolve_non_overlapping_hud_host(rect, &occupied_hud, |h| scale_desc.scale_bar_rect(h))
        {
            let scale_out = emit_viewport_3d_scale_bar_with_shaper(
                node,
                slot_host,
                &scale_desc,
                state,
                &mut shape,
            );
            if !scale_out.primitives.is_empty() || !scale_out.surfaces.is_empty() {
                occupied_hud.push(scale_bounds);
            }
            merge_hud_output(
                &mut primitives,
                &mut payloads,
                &mut sub_hits,
                &mut surfaces,
                &mut overlays,
                scale_out,
            );
        }
    }
    if let Some(stats) = &desc.stats_overlay {
        let mut stats_desc = *stats;
        if stats_desc.z < min_hud_z {
            stats_desc.z = min_hud_z;
        }
        if let Some((slot_host, stats_bounds)) =
            resolve_non_overlapping_hud_host(rect, &occupied_hud, |h| stats_desc.overlay_rect(h))
        {
            let stats_out = emit_viewport_3d_stats_overlay_with_shaper(
                node,
                slot_host,
                &stats_desc,
                state,
                &mut shape,
            );
            if !stats_out.primitives.is_empty() || !stats_out.surfaces.is_empty() {
                occupied_hud.push(stats_bounds);
            }
            merge_hud_output(
                &mut primitives,
                &mut payloads,
                &mut sub_hits,
                &mut surfaces,
                &mut overlays,
                stats_out,
            );
        }
    }

    let mut a11y = A11yNode::new(Role::Image, desc.alt.to_owned(), rect).disabled(state.disabled);
    if desc.interactive {
        a11y = a11y.clickable();
    }

    let focus_visual = (desc.interactive && state.focus_visible && !state.disabled)
        .then(|| FocusVisualSpec::standard(rect, radius[0]));

    WidgetOutput {
        primitives,
        payloads,
        hit,
        sub_hits: sub_hits.into(),
        a11y: Some(a11y),
        focusable: desc.interactive && !state.disabled,
        focus_visual,
        overlays: overlays.into(),
        surfaces: surfaces.into(),
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn left_drag_emits_orbit_delta_with_dpi_normalization() {
        let vp = ViewportId::new(7);
        let mut tracker = Viewport3DPointerTracker::new();
        assert!(tracker.on_pointer_down(vp, PointerButton::Left, false, Vec2::new(10.0, 20.0)));
        assert_eq!(tracker.active_viewport(), Some(vp));
        assert_eq!(tracker.active_mode(), Some(Viewport3DDragMode::Orbit));

        let ev = tracker
            .on_pointer_move(Vec2::new(30.0, 50.0), 2.0)
            .expect("left drag must emit orbit delta");
        assert_eq!(
            ev,
            Viewport3DGestureEvent {
                viewport_id: vp,
                gesture: Viewport3DGesture::OrbitDelta { dx: 10.0, dy: 15.0 },
            }
        );

        // 位移为零时不发射冗余事件。
        assert!(
            tracker
                .on_pointer_move(Vec2::new(30.0, 50.0), 2.0)
                .is_none()
        );
    }

    #[test]
    fn right_drag_and_shift_left_drag_emit_pan_delta() {
        let vp = ViewportId::new(9);
        let mut tracker = Viewport3DPointerTracker::new();

        assert!(tracker.on_pointer_down(vp, PointerButton::Right, false, Vec2::new(100.0, 100.0)));
        assert_eq!(tracker.active_mode(), Some(Viewport3DDragMode::Pan));
        let ev = tracker
            .on_pointer_move(Vec2::new(112.0, 88.0), 1.5)
            .expect("right drag must emit pan delta");
        assert_eq!(
            ev,
            Viewport3DGestureEvent {
                viewport_id: vp,
                gesture: Viewport3DGesture::PanDelta { dx: 8.0, dy: -8.0 },
            }
        );
        assert!(tracker.on_pointer_up(PointerButton::Right));
        assert_eq!(tracker.active_viewport(), None);

        assert!(tracker.on_pointer_down(vp, PointerButton::Left, true, Vec2::new(0.0, 0.0)));
        assert_eq!(tracker.active_mode(), Some(Viewport3DDragMode::Pan));
        let ev = tracker
            .on_pointer_move(Vec2::new(-4.0, 6.0), 1.0)
            .expect("shift+left drag must emit pan delta");
        assert_eq!(
            ev,
            Viewport3DGestureEvent {
                viewport_id: vp,
                gesture: Viewport3DGesture::PanDelta { dx: -4.0, dy: 6.0 },
            }
        );
    }

    #[test]
    fn wheel_and_capture_lifecycle_handle_edge_cases() {
        let vp = ViewportId::new(3);
        let mut tracker = Viewport3DPointerTracker::new();

        // Unmapped side button does not start capture; Middle button starts Pan in Standard preset.
        assert!(!tracker.on_pointer_down(vp, PointerButton::Back, false, Vec2::ZERO));
        assert_eq!(tracker.active_viewport(), None);
        assert!(tracker.on_pointer_down(vp, PointerButton::Middle, false, Vec2::ZERO));
        assert_eq!(tracker.active_drag_mode(), Some(Viewport3DDragMode::Pan));
        assert!(tracker.on_pointer_up(PointerButton::Middle));
        assert_eq!(tracker.active_viewport(), None);

        assert!(tracker.on_pointer_down(vp, PointerButton::Left, false, Vec2::new(5.0, 5.0)));
        // 非匹配按键抬起不得释放捕获。
        assert!(!tracker.on_pointer_up(PointerButton::Right));
        assert_eq!(tracker.active_viewport(), Some(vp));

        // 捕获丢失必须清空状态。
        tracker.on_capture_lost();
        assert_eq!(tracker.active_viewport(), None);
        assert_eq!(tracker.active_mode(), None);
        assert!(
            tracker
                .on_pointer_move(Vec2::new(20.0, 20.0), 1.0)
                .is_none()
        );

        // 滚轮按 DPI 缩放归一化，零值与非有限值返回 None。
        let zoom = Viewport3DPointerTracker::on_wheel(vp, -120.0, 2.0)
            .expect("non-zero wheel delta must emit zoom event");
        assert_eq!(
            zoom,
            Viewport3DGestureEvent {
                viewport_id: vp,
                gesture: Viewport3DGesture::ZoomDelta { delta: -60.0 },
            }
        );
        assert!(Viewport3DPointerTracker::on_wheel(vp, 0.0, 1.0).is_none());
        assert!(Viewport3DPointerTracker::on_wheel(vp, f32::NAN, 1.0).is_none());
        let fallback_scale = Viewport3DPointerTracker::on_wheel(vp, 24.0, 0.0)
            .expect("non-positive dpi scale must fall back to 1.0");
        assert_eq!(
            fallback_scale.gesture,
            Viewport3DGesture::ZoomDelta { delta: 24.0 }
        );
    }

    #[test]
    fn degenerate_rect_emits_no_primitives_or_hit_region() {
        let desc = Viewport3DDesc::new(ViewportId::new(1));
        for rect in [
            Rect::new(0.0, 0.0, 0.0, 100.0),
            Rect::new(0.0, 0.0, 100.0, 0.0),
            Rect::new(0.0, 0.0, -10.0, 100.0),
            Rect::new(0.0, 0.0, f32::NAN, 100.0),
        ] {
            let out = emit_viewport_3d(1, rect, &desc, ControlState::default());
            assert!(out.primitives.is_empty());
            assert!(out.hit.is_none());
            assert!(out.sub_hits.is_empty());
        }
    }

    #[test]
    fn placeholder_and_bound_texture_keep_constant_shape_and_hover_border_transition() {
        let rect = Rect::new(16.0, 24.0, 320.0, 200.0);
        let placeholder_desc = Viewport3DDesc::new(ViewportId::new(2)).with_alt("Scene preview");
        let textured_desc = placeholder_desc.clone().with_texture_slot(Some(42));

        let idle_state = ControlState::default();
        let hover_state = ControlState {
            phase: PointerPhase::Hovered,
            ..ControlState::default()
        };
        let pressed_state = ControlState {
            phase: PointerPhase::Pressed,
            ..ControlState::default()
        };

        let p_idle = emit_viewport_3d(10, rect, &placeholder_desc, idle_state);
        let p_hover = emit_viewport_3d(10, rect, &placeholder_desc, hover_state);
        let p_pressed = emit_viewport_3d(10, rect, &placeholder_desc, pressed_state);
        let t_idle = emit_viewport_3d(10, rect, &textured_desc, idle_state);

        assert_eq!(p_idle.primitives.len(), 2);
        assert_eq!(p_hover.primitives.len(), 2);
        assert_eq!(p_pressed.primitives.len(), 2);
        assert_eq!(t_idle.primitives.len(), 2);
        assert!(p_idle.focus_visual.is_none());

        let focused_state = ControlState {
            focused: true,
            focus_visible: true,
            ..ControlState::default()
        };
        let p_focused = emit_viewport_3d(10, rect, &placeholder_desc, focused_state);
        assert_eq!(p_focused.primitives.len(), 2);
        assert_eq!(
            p_focused.focus_visual,
            Some(FocusVisualSpec::standard(rect, placeholder_desc.radius[0]))
        );

        // 占位与纹理图元类型区分清晰，且绑定槽位写入 border_token_or_tex。
        assert_eq!(p_idle.primitives[0].prim_type(), PrimType::RoundedRect);
        assert_eq!(t_idle.primitives[0].prim_type(), PrimType::Image);
        assert_eq!(t_idle.primitives[0].border_token_or_tex, 42);
        assert_eq!(t_idle.payloads[0].p0, [0.0, 0.0]);
        assert_eq!(t_idle.payloads[0].p1, [1.0, 1.0]);

        // 悬停与按下态必须切换边框令牌。
        assert_ne!(
            p_idle.primitives[1].border_token_or_tex,
            p_hover.primitives[1].border_token_or_tex
        );
        assert_ne!(
            p_hover.primitives[1].border_token_or_tex,
            p_pressed.primitives[1].border_token_or_tex
        );

        // 交互启用时注册 Grab 光标命中区；关闭交互时移除命中区。
        let hit = p_idle.hit.expect("interactive viewport must register hit");
        assert_eq!(hit.cursor, Some(CursorKind::Grab));

        let non_interactive = placeholder_desc.with_interactive(false);
        let ni_out = emit_viewport_3d(10, rect, &non_interactive, focused_state);
        assert_eq!(ni_out.primitives.len(), 2);
        assert!(ni_out.hit.is_none());
        assert!(ni_out.focus_visual.is_none());
    }
}
