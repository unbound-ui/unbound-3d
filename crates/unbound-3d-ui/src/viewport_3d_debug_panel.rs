//! 可直接嵌入任意 `unbound-ui` 桌面窗口的通用 3D 渲染调试检视面板（`Viewport3DDebugInspectorPanel`）。
//!
//! 职责边界与零重复代码设计：
//! - 零直接 Vulkan 依赖，纯 CPU 布局、图元发射、命中测试与无障碍树构建；
//! - 支持自动枚举的中间 Pass 缓冲下拉切换（Beauty / Depth / Normal / CSM Cascade / GTAO / Bloom / HDR 等，
//!   由宿主构图计划动态枚举，绝不硬编码 PBR Pass 名称）；
//! - 支持一键抓图触发与最近快照摘要展示；
//! - 支持 `RenderLayerMask` 分层可见性开关与全显重置；
//! - 支持 Slang 异步热重载状态徽章（Idle / Compiling / OK / Error）、结构化错误诊断提示与手动重载按钮；
//! - 启用 `feature = "host-bridge"` 时可直接绑定 [`unbound_3d_host::Viewport3DHostController`]，
//!   供独立 3D 软件与 `unbound-engine` 编辑器零重复代码直接复用。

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

use crate::viewport_3d::VIEWPORT_3D_DEFAULT_Z;

/// 调试检视面板默认逻辑宽度（与 280px 侧栏停靠面板对齐）。
pub const DEBUG_INSPECTOR_DEFAULT_WIDTH: f32 = 280.0;

/// 调试检视面板默认绘制层级键。
pub const DEBUG_INSPECTOR_DEFAULT_Z: u16 = VIEWPORT_3D_DEFAULT_Z + 14;

/// 调试检视面板底板子节点偏移量。
pub const DEBUG_INSPECTOR_BG_SUB_OFFSET: u64 = 500;

/// 中间缓冲下拉触发按钮子节点偏移量。
pub const DEBUG_INSPECTOR_DROPDOWN_SUB_OFFSET: u64 = 501;

/// 一键抓图按钮子节点偏移量。
pub const DEBUG_INSPECTOR_CAPTURE_SUB_OFFSET: u64 = 502;

/// 渲染层全显重置按钮子节点偏移量。
pub const DEBUG_INSPECTOR_LAYERS_ALL_SUB_OFFSET: u64 = 503;

/// 手动触发着色器热重载按钮子节点偏移量。
pub const DEBUG_INSPECTOR_RELOAD_SUB_OFFSET: u64 = 504;

/// 中间缓冲下拉选项起始子节点偏移量（支持最多 64 个选项）。
pub const DEBUG_INSPECTOR_OPTION_BASE_OFFSET: u64 = 520;

/// `RenderLayerMask` 分层开关按钮起始子节点偏移量（支持最多 64 层）。
pub const DEBUG_INSPECTOR_LAYER_BASE_OFFSET: u64 = 600;

/// 单个下拉列表允许分配的最大选项数量。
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

/// 调试检视面板可本地化英文默认文案表。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Viewport3DDebugInspectorLabels<'a> {
    /// 面板标题。
    pub title: &'a str,
    /// 中间缓冲检视分区标题。
    pub pass_buffer: &'a str,
    /// 默认主输出缓冲名称。
    pub beauty: &'a str,
    /// 一键抓图按钮文案。
    pub capture: &'a str,
    /// 渲染层掩码分区标题。
    pub layers: &'a str,
    /// 渲染层全显按钮文案。
    pub layers_all: &'a str,
    /// 着色器热重载分区标题。
    pub shader_reload: &'a str,
    /// 手动重载按钮文案。
    pub reload_now: &'a str,
    /// 无热重载错误时的提示文案。
    pub no_diagnostics: &'a str,
}

impl Default for Viewport3DDebugInspectorLabels<'static> {
    fn default() -> Self {
        Self {
            title: "Debug Inspector",
            pass_buffer: "Pass Buffer",
            beauty: "Beauty",
            capture: "Capture",
            layers: "Render Layers",
            layers_all: "All",
            shader_reload: "Shader Reload",
            reload_now: "Reload",
            no_diagnostics: "No shader diagnostics.",
        }
    }
}

/// 调试面板中间 Pass 缓冲下拉列表中的单个可选项（由构图计划动态枚举生成）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebugBufferOption {
    /// 选项唯一标识（如 `"beauty"` 或 `"<pass>::<canvas>::<layer>"`）。
    pub id: String,
    /// 面板展示标签（如 `"Beauty"`、`"Depth (prepass_depth)"`、`"CSM Cascade 0"`）。
    pub label: String,
    /// 对应 Pass 逻辑名称（`None` 表示恢复正常 Beauty 主输出）。
    pub pass_name: Option<String>,
    /// 对应画布逻辑名称（`None` 表示使用 Pass 主输出或 Beauty）。
    pub canvas_name: Option<String>,
    /// 重映射模式短标签（如 `"RGB"`、`"Linear Depth"`、`"World Normal"`）。
    pub remap_label: String,
    /// 目标数组切片层索引（普通 2D 画布为 `0`）。
    pub array_layer: u32,
    /// 画布总数组层数。
    pub array_layers: u32,
    /// 当前是否支持零回读实时检视。
    pub inspectable: bool,
}

impl DebugBufferOption {
    /// 构造默认 Beauty 主输出选项（始终作为下拉列表第 0 项）。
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

    /// 判断本选项是否为 Beauty 主输出。
    #[must_use]
    pub const fn is_beauty(&self) -> bool {
        self.pass_name.is_none()
    }
}

/// 调试面板中的单个 `RenderLayerMask` 分层可见性开关项。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebugLayerToggle {
    /// 目标层索引（合法范围 `0..64`）。
    pub bit_index: u32,
    /// 按钮显示标签（如 `"L0"`、`"Scene"`、`"Toon"`）。
    pub label: String,
}

impl DebugLayerToggle {
    /// 创建指定层索引与显示名称的开关项。
    #[must_use]
    pub fn new(bit_index: u32, label: impl Into<String>) -> Self {
        Self {
            bit_index: bit_index.min(RenderLayerMask::MAX_LAYERS - 1),
            label: label.into(),
        }
    }

    /// 返回默认的 8 个通用分层开关（`L0`..`L7`，零硬编码业务语义）。
    #[must_use]
    pub fn default_toggles() -> Vec<Self> {
        (0..8_u32)
            .map(|idx| Self::new(idx, format!("L{idx}")))
            .collect()
    }
}

/// 着色器热重载状态徽章与诊断信息纯数据快照。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShaderReloadBadgeState {
    /// 尚未触发过热重载或未挂载热重载器。
    Idle {
        /// 受监控着色器数量。
        watched_count: usize,
    },
    /// 后台工作线程正在异步编译着色器。
    Compiling {
        /// 正在编译中的任务数。
        pending: usize,
        /// 受监控着色器总数。
        watched_count: usize,
    },
    /// 最近一次热重载成功且无错误。
    Ok {
        /// 当前生效最高版本号。
        version: u64,
        /// 最近一次编译耗时（毫秒）。
        duration_ms: Option<u64>,
        /// 累计成功热重载次数。
        total_succeeded: u64,
    },
    /// 最近一次热重载编译失败（已保留旧版有效 PSO，零黑屏回退）。
    Error {
        /// 失败的着色器 ID。
        shader_id: String,
        /// 错误摘要消息。
        summary: String,
        /// 可选源码定位（如 `"toon.frag.slang:42"`）。
        location: Option<String>,
        /// 当前保留生效的已知可用版本号。
        retained_version: u64,
        /// 累计失败次数。
        total_failed: u64,
    },
}

impl Default for ShaderReloadBadgeState {
    fn default() -> Self {
        Self::Idle { watched_count: 0 }
    }
}

impl ShaderReloadBadgeState {
    /// 生成用于状态徽章展示的紧凑英文状态文本。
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

    /// 若当前处于失败态，返回可供面板展示的单行结构化诊断文本。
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

/// 一键抓图状态与最近快照摘要。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CaptureSnapshotBadge {
    /// 当前排队等待 GPU 回读的抓图请求数量。
    pub pending_count: usize,
    /// 最近一次完成抓图的紧凑摘要（如 `"prepass_depth 640x480"`）。
    pub last_summary: Option<String>,
}

/// 调试检视面板内部可交互子控件标识。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DebugInspectorPart {
    /// 中间缓冲下拉触发按钮。
    DropdownTrigger,
    /// 中间缓冲下拉列表第 `idx` 项。
    DropdownOption(usize),
    /// 一键抓图按钮。
    CaptureButton,
    /// 渲染层全显重置按钮。
    LayerAllButton,
    /// 第 `idx` 个渲染层开关按钮。
    LayerToggle(usize),
    /// 手动触发着色器热重载按钮。
    ReloadButton,
}

impl DebugInspectorPart {
    /// 返回确定性子节点偏移量。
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

    /// 结合基准节点 ID 推导子控件命中节点 ID。
    #[must_use]
    pub const fn hit_node(self, base: u64) -> u64 {
        base.wrapping_add(self.to_sub_offset())
    }

    /// 将命中的子节点 ID 反向解码为对应的 [`DebugInspectorPart`]。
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

/// 调试检视面板点击命中后产出的结构化操作事件。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DebugInspectorAction {
    /// 展开或收起中间缓冲下拉菜单。
    ToggleDropdown {
        /// 切换后的展开状态。
        open: bool,
    },
    /// 切回正常 Beauty 主输出。
    SelectBeauty,
    /// 选中指定索引的中间缓冲检视项。
    SelectBuffer {
        /// 选项在 `buffer_options` 中的索引。
        index: usize,
    },
    /// 触发一键抓取当前激活缓冲或主输出的离屏快照。
    CaptureSnapshot,
    /// 切换指定层索引的可见性位，并返回更新后的完整 [`RenderLayerMask`]。
    ToggleLayerBit {
        /// 被切换的层索引（`0..64`）。
        bit_index: u32,
        /// 切换后的完整掩码。
        mask: RenderLayerMask,
    },
    /// 将所有渲染层重置为全部可见（[`RenderLayerMask::ALL`]）。
    ShowAllLayers,
    /// 手动触发全部受监控 `.slang` 着色器的异步热重载。
    TriggerShaderReload,
}

/// 调试检视面板确定性几何布局快照（用于图元发射、命中区域与纯 CPU 布局单测）。
#[derive(Debug, Clone, PartialEq)]
pub struct DebugInspectorLayout {
    /// 面板外框矩形。
    pub outer: Rect,
    /// 中间缓冲下拉触发框矩形。
    pub dropdown_trigger: Rect,
    /// 一键抓图按钮矩形。
    pub capture_button: Rect,
    /// 展开状态下的中间缓冲下拉选项矩形列表。
    pub dropdown_options: Vec<Rect>,
    /// 渲染层全显按钮矩形。
    pub layers_all_button: Rect,
    /// 各渲染层开关按钮矩形列表。
    pub layer_buttons: Vec<Rect>,
    /// 着色器热重载状态徽章矩形。
    pub reload_badge: Rect,
    /// 手动热重载按钮矩形。
    pub reload_button: Rect,
    /// 热重载诊断摘要框矩形（有错误或显示诊断栏时非空）。
    pub diagnostic_box: Option<Rect>,
    /// 面板内容自然总高度（逻辑像素）。
    pub content_height: f32,
}

/// 可直接嵌入任意 `unbound-ui` 桌面窗口的通用 3D 渲染调试检视面板。
#[derive(Debug, Clone, PartialEq)]
pub struct Viewport3DDebugInspectorPanel {
    /// 动态枚举得到的可检视中间缓冲列表（第 0 项恒为 Beauty）。
    pub buffer_options: Vec<DebugBufferOption>,
    /// 当前选中的缓冲选项索引。
    pub selected_buffer_index: usize,
    /// 中间缓冲下拉菜单是否展开。
    pub dropdown_open: bool,
    /// 可配置的 `RenderLayerMask` 分层开关列表。
    pub layer_toggles: Vec<DebugLayerToggle>,
    /// 当前生效的调试层可见性掩码（默认 [`RenderLayerMask::ALL`]）。
    pub layer_visibility_mask: RenderLayerMask,
    /// 着色器热重载状态徽章与诊断信息。
    pub reload_badge: ShaderReloadBadgeState,
    /// 一键抓图排队与最近快照摘要。
    pub capture_badge: CaptureSnapshotBadge,
    /// 当前悬停的子控件（用于高亮视觉反馈）。
    pub hovered_part: Option<DebugInspectorPart>,
    /// 面板文案表（默认英文）。
    pub labels: Viewport3DDebugInspectorLabels<'static>,
    /// 基础绘制层级键。
    pub z: u16,
    /// 是否发射可交互命中区域。
    pub interactive: bool,
    /// 无障碍区域名称。
    pub alt: &'static str,
}

impl Default for Viewport3DDebugInspectorPanel {
    fn default() -> Self {
        Self::new()
    }
}

impl Viewport3DDebugInspectorPanel {
    /// 创建带默认 Beauty 选项与 8 个通用分层开关的调试检视面板。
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

    /// 替换可检视缓冲选项列表（自动保证第 0 项为 Beauty，并安全钳制当前选中索引）。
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

    /// 自定义 `RenderLayerMask` 分层开关按钮列表。
    #[must_use]
    pub fn with_layer_toggles(mut self, toggles: Vec<DebugLayerToggle>) -> Self {
        self.layer_toggles = toggles;
        self
    }

    /// 设置当前调试层可见性掩码。
    #[must_use]
    pub const fn with_layer_visibility_mask(mut self, mask: RenderLayerMask) -> Self {
        self.layer_visibility_mask = mask;
        self
    }

    /// 设置当前着色器热重载状态徽章快照。
    #[must_use]
    pub fn with_reload_badge(mut self, badge: ShaderReloadBadgeState) -> Self {
        self.reload_badge = badge;
        self
    }

    /// 设置当前抓图状态摘要快照。
    #[must_use]
    pub fn with_capture_badge(mut self, badge: CaptureSnapshotBadge) -> Self {
        self.capture_badge = badge;
        self
    }

    /// 设置基础绘制层级键。
    #[must_use]
    pub const fn with_z(mut self, z: u16) -> Self {
        self.z = z;
        self
    }

    /// 开关交互命中区域发射。
    #[must_use]
    pub const fn with_interactive(mut self, interactive: bool) -> Self {
        self.interactive = interactive;
        self
    }

    /// 返回当前选中的缓冲选项。
    #[must_use]
    pub fn selected_buffer(&self) -> Option<&DebugBufferOption> {
        self.buffer_options.get(self.selected_buffer_index)
    }

    /// 计算面板及所有子控件在给定矩形内的确定性布局。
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

        // 1. 中间 Pass 缓冲下拉 + 一键抓图按钮行。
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

        // 2. RenderLayerMask 分层可见性开关分区。
        let layers_all_button = Rect::new(
            inner_x + inner_w - ALL_BUTTON_WIDTH,
            cursor_y - 2.0,
            ALL_BUTTON_WIDTH,
            18.0,
        );
        cursor_y += SECTION_LABEL_HEIGHT + ITEM_GAP;

        let cols = LAYER_COLUMNS.max(1);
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

        // 3. 着色器热重载状态徽章 + 手动重载按钮 + 诊断框。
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

    /// 处理一次子控件点击命中，更新面板内部状态并返回结构化 [`DebugInspectorAction`]。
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

    /// 使用默认占位字形整形器发射本面板的完整 GPU 图元、命中区域与无障碍树。
    #[must_use]
    pub fn emit(&self, node_id: u64, rect: Rect, state: ControlState) -> WidgetOutput {
        emit_viewport_3d_debug_panel(node_id, rect, self, state)
    }

    /// 使用外部文本整形器发射本面板的完整 GPU 图元、命中区域与无障碍树。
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

/// 发射 [`Viewport3DDebugInspectorPanel`] 的图元与命中区域（无外部字形整形器，用于纯 CPU 测试与无头场景）。
#[must_use]
pub fn emit_viewport_3d_debug_panel(
    node_id: u64,
    rect: Rect,
    panel: &Viewport3DDebugInspectorPanel,
    state: ControlState,
) -> WidgetOutput {
    emit_viewport_3d_debug_panel_with_shaper(node_id, rect, panel, state, |_, _, _| Vec::new())
}

/// 发射 [`Viewport3DDebugInspectorPanel`] 的完整图元、命中区域与无障碍树，支持注入真实文本字形整形器。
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

    // 1. 面板标题栏文本。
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

    // 2. 中间 Pass 缓冲下拉触发器与一键抓图按钮。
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

    let selected_label = panel
        .selected_buffer()
        .map_or(panel.labels.beauty, |opt| opt.label.as_str());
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

    // 展开的中间缓冲选项列表。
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
        let opt_glyphs = shape_text(
            &opt.label,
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

    // 3. RenderLayerMask 分层开关区域。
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

        let btn_glyphs = shape_text(
            &toggle.label,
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

    // 4. 着色器热重载状态徽章、手动重载按钮与诊断提示区。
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

    let badge_text = panel.reload_badge.badge_text();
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
