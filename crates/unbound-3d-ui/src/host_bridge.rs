//! 可选 `host-bridge` 特性：将 [`Viewport3DState`] 无损同步至 `unbound-3d-host` 的
//! [`Viewport3DHostController`]，并提供纯 CPU 确定性视口尺寸、DPI 缩放与指针/滚轮坐标映射辅助。
//!
//! 本模块仅在启用 `feature = "host-bridge"` 时编译，保持默认特性下 `unbound-3d-ui`
//! 与 `unbound-3d-host` 完全平级解耦且零直接 Vulkan 依赖。

use unbound_3d_host::{
    InspectablePassEntry, PassCaptureTarget, PassChannelRemap, PassInspectionTarget,
    ShaderHotReloadStatus, Viewport3DHostController, compute_physical_viewport_extent,
    sanitize_dpi_scale, sanitize_render_scale,
};
use unbound_math::{Rect, Vec2};

use crate::state::Viewport3DState;
use crate::viewport_3d_debug_panel::{
    CaptureSnapshotBadge, DEBUG_INSPECTOR_MAX_OPTIONS, DebugBufferOption, DebugInspectorAction,
    ShaderReloadBadgeState, Viewport3DDebugInspectorPanel,
};

/// 桥接层单次滚轮增量安全绝对值上限，防止极端或非有限输入导致相机距离数值溢出。
pub const MAX_BRIDGE_WHEEL_DELTA: f32 = 1024.0;

#[inline]
fn normalize_zero(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

/// 校验逻辑视口矩形是否有效（原点与宽高均有限，且宽、高严格大于零）。
#[must_use]
pub fn is_valid_viewport_rect(rect: Rect) -> bool {
    rect.origin.x.is_finite()
        && rect.origin.y.is_finite()
        && rect.size.x.is_finite()
        && rect.size.y.is_finite()
        && rect.size.x > 0.0
        && rect.size.y > 0.0
}

/// 将视口逻辑矩形、HiDPI 缩放因子与渲染缩放系数确定性换算为物理像素尺寸；退化或非有限矩形返回 `None`。
#[must_use]
pub fn compute_bridge_viewport_extent(
    viewport_rect: Rect,
    dpi_scale: f32,
    render_scale: f32,
) -> Option<(u32, u32)> {
    if !is_valid_viewport_rect(viewport_rect) {
        return None;
    }
    compute_physical_viewport_extent(
        (viewport_rect.size.x, viewport_rect.size.y),
        dpi_scale,
        render_scale,
    )
}

/// 将逻辑指针坐标确定性映射至视口归一化 UV（钳制于 `[0.0, 1.0]`，规范化 `-0.0 -> 0.0`）；
/// 当指针坐标或视口矩形非有限或退化时返回 `None`（零 panic）。
#[must_use]
pub fn map_pointer_to_viewport_uv(pointer_logical: Vec2, viewport_rect: Rect) -> Option<[f32; 2]> {
    if !pointer_logical.x.is_finite()
        || !pointer_logical.y.is_finite()
        || !is_valid_viewport_rect(viewport_rect)
    {
        return None;
    }
    let u = ((f64::from(pointer_logical.x) - f64::from(viewport_rect.origin.x))
        / f64::from(viewport_rect.size.x))
    .clamp(0.0, 1.0);
    let v = ((f64::from(pointer_logical.y) - f64::from(viewport_rect.origin.y))
        / f64::from(viewport_rect.size.y))
    .clamp(0.0, 1.0);
    if !u.is_finite() || !v.is_finite() {
        return None;
    }
    Some([normalize_zero(u as f32), normalize_zero(v as f32)])
}

/// 将逻辑指针坐标结合清洗后的 HiDPI 与渲染缩放系数映射为物理渲染目标像素坐标；
/// 当输入非有限或视口退化时返回 `None`（零 panic）。
#[must_use]
pub fn map_pointer_to_physical_pixels(
    pointer_logical: Vec2,
    viewport_rect: Rect,
    dpi_scale: f32,
    render_scale: f32,
) -> Option<[f32; 2]> {
    let [u, v] = map_pointer_to_viewport_uv(pointer_logical, viewport_rect)?;
    let (phys_w, phys_h) = compute_bridge_viewport_extent(viewport_rect, dpi_scale, render_scale)?;
    let px = normalize_zero((f64::from(u) * f64::from(phys_w)) as f32);
    let py = normalize_zero((f64::from(v) * f64::from(phys_h)) as f32);
    Some([px, py])
}

/// 清洗滚轮缩放增量：非有限分量回退 `0.0`，有限分量按 `[-1024.0, 1024.0]` 钳制并规范化 `-0.0 -> 0.0`。
/// 同时按清洗后的 HiDPI 缩放因子保持跨分屏确定性。
#[must_use]
pub fn sanitize_wheel_delta(delta: Vec2, dpi_scale: f32) -> [f32; 2] {
    let _safe_dpi = sanitize_dpi_scale(dpi_scale);
    let sanitize_axis = |v: f32| {
        if v.is_finite() {
            normalize_zero(v.clamp(-MAX_BRIDGE_WHEEL_DELTA, MAX_BRIDGE_WHEEL_DELTA))
        } else {
            0.0
        }
    };
    [sanitize_axis(delta.x), sanitize_axis(delta.y)]
}

/// 将 [`Viewport3DState`] 的全部权威状态（轨道相机、上轴、12 种调试着色模式、
/// 完整光照/曝光/IBL 环境配置、地面网格、AABB、MatCap、清屏色、线框与材质覆盖、动态渲染缩放）
/// 无损同步至 [`Viewport3DHostController`]。
pub fn sync_state_to_host_controller(state: &Viewport3DState, host: &Viewport3DHostController) {
    host.set_orbit_camera(&state.camera);
    host.set_lighting(state.lighting);
    host.set_debug_mode(state.shading_mode);
    host.set_ground_grid(
        state.display.show_grid,
        state.camera.up_axis,
        state.display.ground_elevation,
    );
    host.set_aabb_bounds(state.display.show_aabb);
    host.set_clear_color(state.display.clear_color);
    host.set_matcap_texture_id(state.display.matcap_texture_id);
    host.set_wireframe_color(state.display.wireframe_color);
    host.set_wireframe_opacity(state.display.wireframe_opacity);
    host.set_roughness_override(state.display.roughness_override);
    host.set_metallic_override(state.display.metallic_override);
    let sanitized_scale =
        if state.active_render_scale.is_finite() && state.active_render_scale > 0.0 {
            Some(sanitize_render_scale(state.active_render_scale))
        } else {
            None
        };
    host.set_render_scale(sanitized_scale);
}

/// 为 [`Viewport3DState`] 提供的便捷宿主同步扩展 trait。
pub trait Viewport3DStateHostExt {
    /// 将当前 3D 视口状态一键无损同步至 [`Viewport3DHostController`]。
    fn sync_to_host(&self, host: &Viewport3DHostController);
}

impl Viewport3DStateHostExt for Viewport3DState {
    fn sync_to_host(&self, host: &Viewport3DHostController) {
        sync_state_to_host_controller(self, host);
    }
}

/// 将 [`PassChannelRemap`] 格式化为面板展示用英文短标签。
#[must_use]
pub fn remap_display_label(remap: PassChannelRemap) -> &'static str {
    match remap {
        PassChannelRemap::Rgb => "RGB",
        PassChannelRemap::Alpha => "Alpha",
        PassChannelRemap::LinearDepth => "Linear Depth",
        PassChannelRemap::WorldNormal => "World Normal",
        PassChannelRemap::ShadowCascade { .. } => "Shadow Cascade",
        PassChannelRemap::AoGrayscale => "AO Grayscale",
        PassChannelRemap::HdrFalseColor => "HDR False Color",
    }
}

/// 从任意策略自动枚举的 [`InspectablePassEntry`] 列表构建调试面板缓冲下拉选项（严禁硬编码 PBR Pass 名称）。
#[must_use]
pub fn build_buffer_options_from_entries(
    entries: &[InspectablePassEntry],
) -> Vec<DebugBufferOption> {
    let mut options = Vec::with_capacity(entries.len() + 1);
    options.push(DebugBufferOption::beauty());

    for entry in entries {
        if options.len() >= DEBUG_INSPECTOR_MAX_OPTIONS {
            break;
        }
        let lower_canvas = entry.canvas_name.to_ascii_lowercase();
        let lower_pass = entry.pass_name.to_ascii_lowercase();

        if matches!(entry.default_remap, PassChannelRemap::ShadowCascade { .. })
            && entry.array_layers > 1
        {
            for layer in 0..entry.array_layers {
                if options.len() >= DEBUG_INSPECTOR_MAX_OPTIONS {
                    break;
                }
                let id = format!("{}::{}::{}", entry.pass_name, entry.canvas_name, layer);
                let label = format!("CSM Cascade {layer} ({})", entry.canvas_name);
                options.push(DebugBufferOption {
                    id,
                    label,
                    pass_name: Some(entry.pass_name.clone()),
                    canvas_name: Some(entry.canvas_name.clone()),
                    remap_label: remap_display_label(PassChannelRemap::ShadowCascade { layer })
                        .to_owned(),
                    array_layer: layer,
                    array_layers: entry.array_layers,
                    inspectable: entry.inspectable,
                });
            }
            continue;
        }

        let category = match entry.default_remap {
            PassChannelRemap::LinearDepth => "Depth",
            PassChannelRemap::WorldNormal => "Normal",
            PassChannelRemap::ShadowCascade { .. } => "CSM Cascade",
            PassChannelRemap::AoGrayscale => {
                if lower_canvas.contains("gtao") || lower_pass.contains("gtao") {
                    "GTAO"
                } else {
                    "AO"
                }
            }
            PassChannelRemap::HdrFalseColor => {
                if lower_canvas.contains("bloom") || lower_pass.contains("bloom") {
                    "Bloom"
                } else {
                    "HDR"
                }
            }
            PassChannelRemap::Alpha => "Alpha",
            PassChannelRemap::Rgb => {
                if lower_canvas.contains("bloom") || lower_pass.contains("bloom") {
                    "Bloom"
                } else {
                    "Color"
                }
            }
        };

        let id = format!("{}::{}::0", entry.pass_name, entry.canvas_name);
        let label = format!("{category} ({})", entry.canvas_name);
        options.push(DebugBufferOption {
            id,
            label,
            pass_name: Some(entry.pass_name.clone()),
            canvas_name: Some(entry.canvas_name.clone()),
            remap_label: remap_display_label(entry.default_remap).to_owned(),
            array_layer: 0,
            array_layers: entry.array_layers,
            inspectable: entry.inspectable,
        });
    }

    options
}

/// 将宿主 [`ShaderHotReloadStatus`] 映射为面板状态徽章与诊断信息快照。
#[must_use]
pub fn badge_from_reload_status(status: &ShaderHotReloadStatus) -> ShaderReloadBadgeState {
    if status.pending_compilations > 0 {
        return ShaderReloadBadgeState::Compiling {
            pending: status.pending_compilations,
            watched_count: status.watched_count,
        };
    }
    if let Some((shader_id, err)) = &status.last_error {
        let location =
            err.diagnostics
                .first()
                .and_then(|diag| match (diag.file.as_deref(), diag.line) {
                    (Some(file), Some(line)) => Some(format!("{file}:{line}")),
                    (Some(file), None) => Some(file.to_owned()),
                    (None, Some(line)) => Some(format!("line {line}")),
                    (None, None) => None,
                });
        let retained_version = status
            .entries
            .iter()
            .find(|entry| &entry.id == shader_id)
            .map_or(0, |entry| entry.version);
        return ShaderReloadBadgeState::Error {
            shader_id: shader_id.clone(),
            summary: err.summary.clone(),
            location,
            retained_version,
            total_failed: status.total_reloads_failed,
        };
    }
    if status.total_reloads_succeeded > 0 {
        let max_version = status
            .entries
            .iter()
            .map(|entry| entry.version)
            .max()
            .unwrap_or(1);
        return ShaderReloadBadgeState::Ok {
            version: max_version,
            duration_ms: status.last_compile_duration_ms,
            total_succeeded: status.total_reloads_succeeded,
        };
    }
    ShaderReloadBadgeState::Idle {
        watched_count: status.watched_count,
    }
}

/// 从宿主控制器提取当前抓图排队数量与最近快照摘要。
#[must_use]
pub fn capture_badge_from_host(host: &Viewport3DHostController) -> CaptureSnapshotBadge {
    let pending_count = host.pending_capture_count();
    let last_summary = host.last_captured_snapshot().map(|snap| {
        format!(
            "{} {}x{} (#{:08x})",
            snap.summary.canvas_name,
            snap.summary.width,
            snap.summary.height,
            (snap.summary.raw_hash_fnv1a & 0xFFFF_FFFF) as u32
        )
    });
    CaptureSnapshotBadge {
        pending_count,
        last_summary,
    }
}

/// 将调试面板的某个 [`DebugBufferOption`] 结合宿主枚举条目解析为 [`PassInspectionTarget`]。
#[must_use]
pub fn inspection_target_for_option(
    option: &DebugBufferOption,
    entries: &[InspectablePassEntry],
) -> Option<PassInspectionTarget> {
    let pass_name = option.pass_name.as_ref()?;
    let canvas_name = option.canvas_name.as_ref()?;
    let matched = entries
        .iter()
        .find(|entry| &entry.pass_name == pass_name && &entry.canvas_name == canvas_name);
    let remap = match matched {
        Some(entry) if matches!(entry.default_remap, PassChannelRemap::ShadowCascade { .. }) => {
            PassChannelRemap::ShadowCascade {
                layer: option.array_layer,
            }
        }
        Some(entry) => entry.default_remap,
        None => PassChannelRemap::Rgb,
    };
    Some(
        PassInspectionTarget::pass_canvas(pass_name.clone(), canvas_name.clone(), remap)
            .with_array_layer(option.array_layer),
    )
}

/// 从 [`Viewport3DHostController`] 实时同步可检视缓冲列表、当前检视项、层掩码、抓图摘要与热重载诊断至调试面板。
pub fn sync_debug_panel_from_host(
    panel: &mut Viewport3DDebugInspectorPanel,
    host: &Viewport3DHostController,
) {
    let entries = host.list_inspectable_passes();
    let options = build_buffer_options_from_entries(&entries);
    panel.buffer_options = options;

    if let Some(active) = host.active_pass_inspection() {
        let active_layer = active.effective_array_layer();
        if let Some(idx) = panel.buffer_options.iter().position(|opt| {
            opt.pass_name.as_deref() == Some(active.capture.pass_name.as_str())
                && opt.canvas_name.as_deref() == active.capture.canvas_name.as_deref()
                && opt.array_layer == active_layer
        }) {
            panel.selected_buffer_index = idx;
        } else {
            panel.selected_buffer_index = 0;
        }
    } else {
        panel.selected_buffer_index = 0;
    }

    panel.layer_visibility_mask = host.debug_layer_visibility_mask();
    panel.reload_badge = badge_from_reload_status(&host.shader_reload_status());
    panel.capture_badge = capture_badge_from_host(host);
}

/// 将调试面板产生的一次 [`DebugInspectorAction`] 应用到 [`Viewport3DHostController`]。
pub fn apply_debug_panel_action_to_host(
    panel: &mut Viewport3DDebugInspectorPanel,
    action: &DebugInspectorAction,
    host: &Viewport3DHostController,
) -> Result<(), String> {
    match action {
        DebugInspectorAction::ToggleDropdown { .. } => Ok(()),
        DebugInspectorAction::SelectBeauty => host
            .set_pass_inspection(None)
            .map_err(|err| err.to_string()),
        DebugInspectorAction::SelectBuffer { index } => {
            let Some(option) = panel.buffer_options.get(*index) else {
                return Err(format!("invalid debug buffer option index {index}"));
            };
            let entries = host.list_inspectable_passes();
            let target = inspection_target_for_option(option, &entries);
            host.set_pass_inspection(target)
                .map_err(|err| err.to_string())
        }
        DebugInspectorAction::CaptureSnapshot => {
            let entries = host.list_inspectable_passes();
            let capture_target = if let Some(active) = host.active_pass_inspection() {
                active.capture
            } else if let Some(last_entry) = entries.last() {
                PassCaptureTarget::pass_canvas(
                    last_entry.pass_name.clone(),
                    last_entry.canvas_name.clone(),
                )
            } else {
                return Err("no inspectable pass available to capture".to_owned());
            };
            let _ = host
                .capture_pass_snapshot(capture_target)
                .map_err(|err| err.to_string())?;
            panel.capture_badge = capture_badge_from_host(host);
            Ok(())
        }
        DebugInspectorAction::ToggleLayerBit { mask, .. } => {
            host.set_debug_layer_visibility_mask(*mask);
            Ok(())
        }
        DebugInspectorAction::ShowAllLayers => {
            host.set_debug_layer_visibility_mask(unbound_3d_core::RenderLayerMask::ALL);
            Ok(())
        }
        DebugInspectorAction::TriggerShaderReload => {
            let _ = host.trigger_shader_reload_all();
            let _ = host.poll_shader_hot_reload();
            panel.reload_badge = badge_from_reload_status(&host.shader_reload_status());
            Ok(())
        }
    }
}

impl Viewport3DDebugInspectorPanel {
    /// 从 [`Viewport3DHostController`] 一键同步可检视缓冲清单、层掩码、抓图状态与热重载诊断。
    pub fn sync_from_host(&mut self, host: &Viewport3DHostController) {
        sync_debug_panel_from_host(self, host);
    }

    /// 将面板产出的 [`DebugInspectorAction`] 直接下发至 [`Viewport3DHostController`]。
    pub fn apply_action_to_host(
        &mut self,
        action: &DebugInspectorAction,
        host: &Viewport3DHostController,
    ) -> Result<(), String> {
        apply_debug_panel_action_to_host(self, action, host)
    }

    /// 一站式处理面板点击命中并同步应用至 [`Viewport3DHostController`]（供独立 3D 应用与编辑器直接调用）。
    pub fn handle_hit_with_host(
        &mut self,
        base_node_id: u64,
        hit_node: u64,
        host: &Viewport3DHostController,
    ) -> Option<DebugInspectorAction> {
        let action = self.handle_hit(base_node_id, hit_node)?;
        let _ = self.apply_action_to_host(&action, host);
        Some(action)
    }
}
