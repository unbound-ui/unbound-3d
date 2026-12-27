include!(concat!(env!("OUT_DIR"), "/i18n_generated.rs"));

use unbound_3d_core::{CullMode, DebugShadingMode, RenderQualityTier, UpAxis};
use unbound_3d_ui::{
    LightDirectionPad3DLabels, Viewport3DCameraInspectorLabels, Viewport3DDebugInspectorLabels,
    Viewport3DNavigationPreset, Viewport3DStatsOverlayLabels, Viewport3DToolbarLabels,
};
use unbound_i18n::Locale;

impl SandboxStrings {
    #[must_use]
    pub const fn toolbar_labels(self) -> Viewport3DToolbarLabels<'static> {
        Viewport3DToolbarLabels {
            shading_solid_lit: self.tb_shading_solid_lit,
            shading_solid_wireframe: self.tb_shading_solid_wireframe,
            shading_faceted: self.tb_shading_faceted,
            shading_normals: self.tb_shading_normals,
            shading_wireframe: self.tb_shading_wireframe,
            shading_point_cloud: self.tb_shading_point_cloud,
            shading_uv_checker: self.tb_shading_uv_checker,
            shading_tangent: self.tb_shading_tangent,
            shading_vertex_color: self.tb_shading_vertex_color,
            shading_depth: self.tb_shading_depth,
            shading_overdraw: self.tb_shading_overdraw,
            shading_matcap: self.tb_shading_matcap,
            shading_picker_label: self.tb_shading_picker_label,
            shading_prev: self.btn_prev_mode,
            shading_next: self.tb_shading_next,
            projection_perspective: self.tb_projection_perspective,
            projection_orthographic: self.tb_projection_orthographic,
            grid: self.tb_grid,
            aabb: self.tb_aabb,
            turntable: self.tb_turntable,
            reset_camera: self.tb_reset_camera,
            focus_bounds: self.tb_focus_bounds,
            camera_inspector: self.tb_camera_inspector,
        }
    }

    #[must_use]
    pub const fn stats_overlay_labels(self) -> Viewport3DStatsOverlayLabels<'static> {
        Viewport3DStatsOverlayLabels {
            badge: self.stats_badge,
            vertices: self.stats_vertices,
            triangles: self.stats_triangles,
            bounds: self.stats_bounds,
            scale: self.stats_scale,
            projection: self.stats_projection,
            perspective: self.stats_perspective,
            orthographic: self.stats_orthographic,
        }
    }

    #[must_use]
    pub const fn scale_unit_label(self) -> &'static str {
        self.scale_unit_meter
    }

    #[must_use]
    pub const fn camera_inspector_labels(self) -> Viewport3DCameraInspectorLabels<'static> {
        Viewport3DCameraInspectorLabels {
            title: self.cam_title,
            presets: self.cam_presets,
            front: self.cam_front,
            back: self.cam_back,
            left: self.cam_left,
            right: self.cam_right,
            top: self.cam_top,
            bottom: self.cam_bottom,
            projection: self.cam_projection,
            perspective: self.cam_perspective,
            orthographic: self.cam_orthographic,
            up_axis: self.cam_up_axis,
            y_up: self.cam_y_up,
            z_up: self.cam_z_up,
            yaw: self.cam_yaw,
            pitch: self.cam_pitch,
            distance: self.cam_distance,
            target_x: self.cam_target_x,
            target_y: self.cam_target_y,
            target_z: self.cam_target_z,
            fov: self.cam_fov,
            clip_mode: self.cam_clip_mode,
            clip_auto: self.cam_clip_auto,
            clip_manual: self.cam_clip_manual,
            near: self.cam_near,
            far: self.cam_far,
            reset_camera: self.btn_reset_camera,
            clip_clamp_near_warning: self.cam_clip_clamp_near_warning,
            clip_clamp_far_warning: self.cam_clip_clamp_far_warning,
            unit_deg: self.unit_deg,
            not_available: "--",
        }
    }

    #[must_use]
    pub const fn light_direction_pad_labels(self) -> LightDirectionPad3DLabels<'static> {
        LightDirectionPad3DLabels {
            title: self.light_title,
            exposure: self.light_exposure,
            env_rotation: self.light_env_rotation,
            env_intensity: self.light_env_intensity,
            roughness: self.light_roughness,
            metallic: self.light_metallic,
            wireframe_opacity: self.light_wireframe_opacity,
            wireframe_color: self.light_wireframe_color,
            key_light_intensity: self.light_key_intensity,
            key_light_color: self.light_key_color,
            azimuth: self.light_azimuth,
            elevation: self.light_elevation,
            clear_override: self.btn_clear_override,
            overridden_badge: self.badge_override_active,
            reset_lighting: self.btn_reset_lighting,
            reset_material: self.btn_reset_material,
            native_value: self.badge_asset_default,
            unit_deg: self.unit_deg,
        }
    }

    #[must_use]
    pub const fn nav_preset_label(self, preset: Viewport3DNavigationPreset) -> &'static str {
        match preset {
            Viewport3DNavigationPreset::Standard => self.nav_standard,
            Viewport3DNavigationPreset::Blender => self.nav_blender,
            Viewport3DNavigationPreset::Maya => self.nav_maya,
        }
    }

    #[must_use]
    pub const fn shading_mode_label(self, mode: DebugShadingMode) -> &'static str {
        match mode {
            DebugShadingMode::SolidLit => self.tb_shading_solid_lit,
            DebugShadingMode::Wireframe => self.tb_shading_wireframe,
            DebugShadingMode::Normals => self.tb_shading_normals,
            DebugShadingMode::PointCloud => self.tb_shading_point_cloud,
            DebugShadingMode::Faceted => self.tb_shading_faceted,
            DebugShadingMode::SolidWithWireframe => self.tb_shading_solid_wireframe,
            DebugShadingMode::UvChecker => self.tb_shading_uv_checker,
            DebugShadingMode::Tangent => self.tb_shading_tangent,
            DebugShadingMode::VertexColor => self.tb_shading_vertex_color,
            DebugShadingMode::Depth => self.tb_shading_depth,
            DebugShadingMode::Overdraw => self.tb_shading_overdraw,
            DebugShadingMode::MatCap => self.tb_shading_matcap,
        }
    }

    #[must_use]
    pub const fn quality_tier_label(self, tier: RenderQualityTier) -> &'static str {
        match tier {
            RenderQualityTier::Preview => self.quality_preview,
            RenderQualityTier::Studio => self.quality_studio,
            RenderQualityTier::Ultra => self.quality_ultra,
        }
    }

    #[must_use]
    pub const fn up_axis_label(self, axis: UpAxis) -> &'static str {
        match axis {
            UpAxis::YUp => self.cam_y_up,
            UpAxis::ZUp => self.cam_z_up,
        }
    }

    #[must_use]
    pub const fn debug_inspector_labels(self) -> Viewport3DDebugInspectorLabels<'static> {
        Viewport3DDebugInspectorLabels {
            title: self.debug_panel_title,
            pass_buffer: self.debug_panel_pass_buffer,
            beauty: self.debug_panel_beauty,
            capture: self.debug_panel_capture,
            layers: self.debug_panel_layers,
            layers_all: self.debug_panel_layers_all,
            shader_reload: self.debug_panel_shader_reload,
            reload_now: self.debug_panel_reload_now,
            no_diagnostics: self.debug_panel_no_diagnostics,
            badge_idle: self.debug_panel_badge_idle,
            badge_compiling: self.debug_panel_badge_compiling,
            badge_ok: self.debug_panel_badge_ok,
            badge_error: self.debug_panel_badge_error,
        }
    }

    #[must_use]
    pub const fn cull_mode_label(self, mode: CullMode) -> &'static str {
        match mode {
            CullMode::Back => self.cull_mode_back,
            CullMode::Front => self.cull_mode_front,
            CullMode::None => self.cull_mode_none,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NoticeDescriptor {
    NavPresetKeptCustom { preset: Viewport3DNavigationPreset },
    NavPresetRestoredDefaults { preset: Viewport3DNavigationPreset },
    ClipNearClamped { clamped_value: String },
    ClipFarClamped { clamped_value: String },
    ShadowsUnlitDisabled,
    Undone { action_label: String },
    Redone { action_label: String },
    GestureCancelled,
    UpdaterRestartDeferred { version_tag: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedNotice {
    pub source_key: &'static str,
    pub message: String,
    pub primary_action_label: Option<&'static str>,
    pub secondary_action_label: Option<&'static str>,
}

impl NoticeDescriptor {
    #[must_use]
    pub const fn source_key(&self) -> &'static str {
        match self {
            Self::NavPresetKeptCustom { .. } | Self::NavPresetRestoredDefaults { .. } => {
                "nav_preset"
            }
            Self::ClipNearClamped { .. } | Self::ClipFarClamped { .. } => "clip_clamp",
            Self::ShadowsUnlitDisabled => "shadows_unlit",
            Self::Undone { .. } | Self::Redone { .. } | Self::GestureCancelled => "history",
            Self::UpdaterRestartDeferred { .. } => "updater",
        }
    }

    #[must_use]
    pub fn render_for_locale(&self, locale: Locale) -> RenderedNotice {
        let s = SandboxStrings::for_locale(locale);
        let source_key = self.source_key();
        match self {
            Self::NavPresetKeptCustom { preset } => RenderedNotice {
                source_key,
                message: s.fmt_nav_preset_switched_kept_custom(s.nav_preset_label(*preset)),
                primary_action_label: Some(s.nav_restore_preset_defaults),
                secondary_action_label: Some(s.btn_undo),
            },
            Self::NavPresetRestoredDefaults { preset } => RenderedNotice {
                source_key,
                message: s.fmt_nav_preset_restored_defaults(s.nav_preset_label(*preset)),
                primary_action_label: None,
                secondary_action_label: Some(s.btn_undo),
            },
            Self::ClipNearClamped { clamped_value } => RenderedNotice {
                source_key,
                message: s.fmt_clip_clamped_near_notice(clamped_value),
                primary_action_label: None,
                secondary_action_label: Some(s.updater_btn_dismiss),
            },
            Self::ClipFarClamped { clamped_value } => RenderedNotice {
                source_key,
                message: s.fmt_clip_clamped_far_notice(clamped_value),
                primary_action_label: None,
                secondary_action_label: Some(s.updater_btn_dismiss),
            },
            Self::ShadowsUnlitDisabled => RenderedNotice {
                source_key,
                message: String::from(s.shadows_unlit_disabled_hint),
                primary_action_label: None,
                secondary_action_label: Some(s.updater_btn_dismiss),
            },
            Self::Undone { action_label } => RenderedNotice {
                source_key,
                message: s.fmt_notice_undone(action_label),
                primary_action_label: Some(s.btn_redo),
                secondary_action_label: None,
            },
            Self::Redone { action_label } => RenderedNotice {
                source_key,
                message: s.fmt_notice_redone(action_label),
                primary_action_label: Some(s.btn_undo),
                secondary_action_label: None,
            },
            Self::GestureCancelled => RenderedNotice {
                source_key,
                message: String::from(s.notice_gesture_cancelled),
                primary_action_label: None,
                secondary_action_label: None,
            },
            Self::UpdaterRestartDeferred { version_tag } => RenderedNotice {
                source_key,
                message: s.fmt_updater_status_restart_deferred(version_tag),
                primary_action_label: Some(s.updater_btn_restart_now),
                secondary_action_label: Some(s.updater_btn_dismiss),
            },
        }
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ActiveNoticeState {
    active: Option<NoticeDescriptor>,
}

impl ActiveNoticeState {
    #[must_use]
    pub const fn new() -> Self {
        Self { active: None }
    }

    pub fn show(&mut self, descriptor: NoticeDescriptor) {
        self.active = Some(descriptor);
    }

    pub fn clear(&mut self) {
        self.active = None;
    }

    pub fn clear_if_source(&mut self, source_key: &str) {
        if self
            .active
            .as_ref()
            .is_some_and(|notice| notice.source_key() == source_key)
        {
            self.active = None;
        }
    }

    #[must_use]
    pub const fn active(&self) -> Option<&NoticeDescriptor> {
        self.active.as_ref()
    }

    #[must_use]
    pub fn render_for_locale(&self, locale: Locale) -> Option<RenderedNotice> {
        self.active
            .as_ref()
            .map(|notice| notice.render_for_locale(locale))
    }
}

#[cfg(test)]
mod tests {
    use super::{ActiveNoticeState, NoticeDescriptor, SandboxStrings};
    use unbound_3d_ui::Viewport3DNavigationPreset;
    use unbound_i18n::Locale;

    #[test]
    fn all_seven_locales_static_strings_are_populated_and_isolated() {
        let non_en_locales = [Locale::JaJp, Locale::KoKr, Locale::DeDe, Locale::FrFr];

        type CatalogField = (&'static str, fn(&SandboxStrings) -> &str);
        let catalog_fields: [CatalogField; 70] = [
            ("app_title", |s| s.app_title),
            ("viewport_alt", |s| s.viewport_alt),
            ("preset_torus_knot", |s| s.preset_torus_knot),
            ("preset_uv_sphere", |s| s.preset_uv_sphere),
            ("preset_beveled_cube", |s| s.preset_beveled_cube),
            ("btn_prev_mode", |s| s.btn_prev_mode),
            ("btn_matcap_tex", |s| s.btn_matcap_tex),
            ("quality_preview", |s| s.quality_preview),
            ("quality_studio", |s| s.quality_studio),
            ("quality_ultra", |s| s.quality_ultra),
            ("btn_shadows", |s| s.btn_shadows),
            ("btn_front_ccw", |s| s.btn_front_ccw),
            ("btn_front_cw", |s| s.btn_front_cw),
            ("btn_axis_y_up", |s| s.btn_axis_y_up),
            ("btn_axis_z_up", |s| s.btn_axis_z_up),
            ("nav_standard", |s| s.nav_standard),
            ("nav_blender", |s| s.nav_blender),
            ("nav_maya", |s| s.nav_maya),
            ("nav_preset_custom_badge", |s| s.nav_preset_custom_badge),
            ("nav_restore_preset_defaults", |s| {
                s.nav_restore_preset_defaults
            }),
            ("nav_confirm_restore_title", |s| s.nav_confirm_restore_title),
            ("nav_advanced_orbit_sensitivity", |s| {
                s.nav_advanced_orbit_sensitivity
            }),
            ("nav_advanced_invert_y", |s| s.nav_advanced_invert_y),
            ("nav_advanced_inertia", |s| s.nav_advanced_inertia),
            ("nav_advanced_drs", |s| s.nav_advanced_drs),
            ("btn_vertex_anim", |s| s.btn_vertex_anim),
            ("btn_turntable", |s| s.btn_turntable),
            ("tb_shading_solid_lit", |s| s.tb_shading_solid_lit),
            ("tb_shading_normals", |s| s.tb_shading_normals),
            ("tb_shading_wireframe", |s| s.tb_shading_wireframe),
            ("tb_grid", |s| s.tb_grid),
            ("tb_reset_camera", |s| s.tb_reset_camera),
            ("tb_focus_bounds", |s| s.tb_focus_bounds),
            ("stats_badge", |s| s.stats_badge),
            ("stats_vertices", |s| s.stats_vertices),
            ("stats_triangles", |s| s.stats_triangles),
            ("cam_title", |s| s.cam_title),
            ("cam_presets", |s| s.cam_presets),
            ("cam_clip_auto", |s| s.cam_clip_auto),
            ("cam_clip_manual", |s| s.cam_clip_manual),
            ("light_title", |s| s.light_title),
            ("light_exposure", |s| s.light_exposure),
            ("light_roughness", |s| s.light_roughness),
            ("light_metallic", |s| s.light_metallic),
            ("shadows_unlit_disabled_hint", |s| {
                s.shadows_unlit_disabled_hint
            }),
            ("btn_undo", |s| s.btn_undo),
            ("btn_redo", |s| s.btn_redo),
            ("btn_reset_camera", |s| s.btn_reset_camera),
            ("btn_reset_lighting", |s| s.btn_reset_lighting),
            ("btn_reset_material", |s| s.btn_reset_material),
            ("btn_clear_override", |s| s.btn_clear_override),
            ("shortcut_help_title", |s| s.shortcut_help_title),
            ("shortcut_input_paused", |s| s.shortcut_input_paused),
            ("tab_camera", |s| s.tab_camera),
            ("tab_lighting_material", |s| s.tab_lighting_material),
            ("tab_scene_updates", |s| s.tab_scene_updates),
            ("updater_btn_check_updates", |s| s.updater_btn_check_updates),
            ("updater_btn_cancel", |s| s.updater_btn_cancel),
            ("updater_btn_cancel_check", |s| s.updater_btn_cancel_check),
            ("updater_btn_open_releases", |s| s.updater_btn_open_releases),
            ("updater_btn_resume", |s| s.updater_btn_resume),
            ("updater_btn_pause", |s| s.updater_btn_pause),
            ("updater_btn_restart_and_update", |s| {
                s.updater_btn_restart_and_update
            }),
            ("updater_btn_restart_now", |s| s.updater_btn_restart_now),
            ("updater_btn_remind_later", |s| s.updater_btn_remind_later),
            ("updater_btn_resume_update", |s| s.updater_btn_resume_update),
            ("updater_btn_retry_check", |s| s.updater_btn_retry_check),
            ("updater_btn_releases", |s| s.updater_btn_releases),
            ("updater_btn_recheck", |s| s.updater_btn_recheck),
            ("updater_btn_dismiss", |s| s.updater_btn_dismiss),
        ];

        let en = SandboxStrings::for_locale(Locale::EnUs);
        let zh_cn = SandboxStrings::for_locale(Locale::ZhCn);
        let zh_tw = SandboxStrings::for_locale(Locale::ZhTw);

        for (key, getter) in catalog_fields {
            for locale in Locale::ALL {
                let s = SandboxStrings::for_locale(locale);
                assert!(!getter(&s).is_empty(), "empty `{key}` for {locale:?}");
            }
            let same_cjk = matches!(
                key,
                "app_title"
                    | "btn_matcap_tex"
                    | "quality_studio"
                    | "updater_btn_cancel"
                    | "nav_blender"
                    | "nav_maya"
                    | "btn_redo"
                    | "tb_shading_solid_lit"
                    | "tb_focus_bounds"
                    | "stats_triangles"
                    | "light_exposure"
                    | "light_roughness"
            );
            if !same_cjk {
                assert_ne!(
                    getter(&zh_tw),
                    getter(&zh_cn),
                    "zh-TW `{key}` must not collapse to zh-CN"
                );
            }
            for locale in non_en_locales {
                let s = SandboxStrings::for_locale(locale);
                let is_cognate = matches!(
                    (locale, key),
                    (
                        _,
                        "app_title"
                            | "btn_matcap_tex"
                            | "nav_standard"
                            | "nav_blender"
                            | "nav_maya"
                            | "quality_studio"
                            | "quality_ultra"
                    ) | (
                        Locale::DeDe,
                        "btn_front_ccw" | "btn_front_cw" | "updater_btn_releases"
                    ) | (Locale::FrFr, "updater_btn_pause" | "stats_badge")
                );
                if !is_cognate {
                    assert_ne!(
                        getter(&s),
                        getter(&en),
                        "{locale:?} `{key}` must not fall back to en-US"
                    );
                }
            }
        }
    }

    #[test]
    fn all_seven_locales_formatted_strings_include_placeholders_and_differ() {
        let en = SandboxStrings::for_locale(Locale::EnUs);
        let zh_cn = SandboxStrings::for_locale(Locale::ZhCn);
        let zh_tw = SandboxStrings::for_locale(Locale::ZhTw);

        for locale in Locale::ALL {
            let s = SandboxStrings::for_locale(locale);
            let up_to_date = s.fmt_updater_status_up_to_date("0.1.0");
            assert!(up_to_date.contains("0.1.0"));
            let avail = s.fmt_updater_status_available_with_size(
                s.updater_size_kind_delta,
                "1.2 MiB",
                "v0.2.0",
            );
            assert!(avail.contains("v0.2.0") && avail.contains("1.2 MiB"));
            let dl_btn = s.fmt_updater_btn_download("v0.2.0");
            assert!(dl_btn.contains("v0.2.0"));
            let diag1 = s.fmt_diag_line_1("SolidLit", 2048, "Studio");
            assert!(
                diag1.contains("SolidLit") && diag1.contains("2048") && diag1.contains("Studio")
            );
            let diag2 = s.fmt_diag_line_2(42, "YUp", 512);
            assert!(diag2.contains("42") && diag2.contains("YUp") && diag2.contains("512"));
            let next_btn = s.fmt_btn_next_mode("Normals");
            assert!(next_btn.contains("Normals"));
            let cull_btn = s.fmt_btn_cull_mode("Back");
            assert!(cull_btn.contains("Back"));
            let clip_near = s.fmt_clip_clamped_near_notice("0.01");
            assert!(clip_near.contains("0.01"));
            let clip_far = s.fmt_clip_clamped_far_notice("100.0");
            assert!(clip_far.contains("100.0"));
            let nav_kept = s.fmt_nav_preset_switched_kept_custom("Blender");
            assert!(nav_kept.contains("Blender"));
            let deferred = s.fmt_updater_status_restart_deferred("v0.2.0");
            assert!(deferred.contains("v0.2.0"));

            if matches!(
                locale,
                Locale::JaJp | Locale::KoKr | Locale::DeDe | Locale::FrFr
            ) {
                assert_ne!(up_to_date, en.fmt_updater_status_up_to_date("0.1.0"));
                assert_ne!(dl_btn, en.fmt_updater_btn_download("v0.2.0"));
                assert_ne!(next_btn, en.fmt_btn_next_mode("Normals"));
                assert_ne!(clip_near, en.fmt_clip_clamped_near_notice("0.01"));
                assert_ne!(nav_kept, en.fmt_nav_preset_switched_kept_custom("Blender"));
            }
        }

        assert_ne!(
            zh_tw.fmt_updater_status_up_to_date("0.1.0"),
            zh_cn.fmt_updater_status_up_to_date("0.1.0")
        );
        assert_ne!(
            zh_tw.fmt_updater_status_available_managed("v0.2.0"),
            zh_cn.fmt_updater_status_available_managed("v0.2.0")
        );
        assert_ne!(
            zh_tw.fmt_updater_btn_download("v0.2.0"),
            zh_cn.fmt_updater_btn_download("v0.2.0")
        );
        assert_ne!(
            zh_tw.fmt_nav_preset_switched_kept_custom("Blender"),
            zh_cn.fmt_nav_preset_switched_kept_custom("Blender")
        );
    }

    #[test]
    fn active_notice_retranslates_dynamically_on_locale_switch() {
        let mut notice_state = ActiveNoticeState::new();
        notice_state.show(NoticeDescriptor::NavPresetKeptCustom {
            preset: Viewport3DNavigationPreset::Blender,
        });

        let en = notice_state.render_for_locale(Locale::EnUs);
        let zh = notice_state.render_for_locale(Locale::ZhCn);
        let ja = notice_state.render_for_locale(Locale::JaJp);
        assert!(en.is_some() && zh.is_some() && ja.is_some());
        if let (Some(en_r), Some(zh_r), Some(ja_r)) = (en, zh, ja) {
            assert_eq!(en_r.source_key, "nav_preset");
            assert!(en_r.message.contains("Blender"));
            assert!(zh_r.message.contains("Blender"));
            assert!(ja_r.message.contains("Blender"));
            assert_ne!(en_r.message, zh_r.message);
            assert_ne!(en_r.message, ja_r.message);
            assert_ne!(en_r.primary_action_label, zh_r.primary_action_label);
        }

        notice_state.clear_if_source("clip_clamp");
        assert!(notice_state.active().is_some());
        notice_state.clear_if_source("nav_preset");
        assert!(notice_state.active().is_none());
    }

    #[test]
    fn widget_label_builders_populate_all_five_components() {
        for locale in Locale::ALL {
            let s = SandboxStrings::for_locale(locale);
            let tb = s.toolbar_labels();
            assert!(!tb.shading_solid_lit.is_empty());
            assert!(!tb.camera_inspector.is_empty());
            let stats = s.stats_overlay_labels();
            assert!(!stats.badge.is_empty());
            assert!(!stats.orthographic.is_empty());
            assert!(!s.scale_unit_label().is_empty());
            let cam = s.camera_inspector_labels();
            assert!(!cam.title.is_empty());
            assert!(!cam.clip_manual.is_empty());
            let light = s.light_direction_pad_labels();
            assert!(!light.title.is_empty());
            assert!(!light.wireframe_color.is_empty());
        }
    }

    #[test]
    fn localized_enum_helpers_and_residual_labels_cover_all_seven_locales() {
        use unbound_3d_core::{CullMode, DebugShadingMode, RenderQualityTier, UpAxis};

        let en = SandboxStrings::for_locale(Locale::EnUs);
        for locale in Locale::ALL {
            let s = SandboxStrings::for_locale(locale);
            let tb = s.toolbar_labels();
            let cam = s.camera_inspector_labels();
            let light = s.light_direction_pad_labels();
            assert!(!tb.shading_picker_label.is_empty());
            assert!(!tb.shading_next.is_empty());
            assert!(!cam.clip_clamp_near_warning.is_empty());
            assert!(!cam.clip_clamp_far_warning.is_empty());
            assert!(!cam.unit_deg.is_empty());
            assert_eq!(cam.unit_deg, light.unit_deg);

            for mode in DebugShadingMode::ALL {
                assert!(!s.shading_mode_label(mode).is_empty());
            }
            for tier in [
                RenderQualityTier::Preview,
                RenderQualityTier::Studio,
                RenderQualityTier::Ultra,
            ] {
                assert!(!s.quality_tier_label(tier).is_empty());
            }
            for axis in [UpAxis::YUp, UpAxis::ZUp] {
                assert!(!s.up_axis_label(axis).is_empty());
            }
            for cull in [CullMode::Back, CullMode::Front, CullMode::None] {
                assert!(!s.cull_mode_label(cull).is_empty());
            }

            if locale != Locale::EnUs {
                assert_ne!(tb.shading_picker_label, en.tb_shading_picker_label);
                assert_ne!(tb.shading_next, en.tb_shading_next);
                assert_ne!(cam.clip_clamp_near_warning, en.cam_clip_clamp_near_warning);
                assert_ne!(cam.clip_clamp_far_warning, en.cam_clip_clamp_far_warning);
                assert_ne!(s.cull_mode_label(CullMode::Back), en.cull_mode_back);
            }
        }
    }

    #[test]
    fn debug_inspector_and_settings_strings_cover_all_seven_locales() {
        let en = SandboxStrings::for_locale(Locale::EnUs);
        for locale in Locale::ALL {
            let s = SandboxStrings::for_locale(locale);
            let dbg = s.debug_inspector_labels();
            for value in [
                dbg.title,
                dbg.pass_buffer,
                dbg.beauty,
                dbg.capture,
                dbg.layers,
                dbg.layers_all,
                dbg.shader_reload,
                dbg.reload_now,
                dbg.no_diagnostics,
                dbg.badge_idle,
                dbg.badge_compiling,
                dbg.badge_ok,
                dbg.badge_error,
                s.debug_layer_pbr_colonnade,
                s.debug_layer_toon_face,
                s.debug_layer_toon_cloth,
                s.debug_layer_extra,
                s.settings_sec_rendering,
                s.settings_sec_viewport,
                s.settings_sec_camera,
                s.settings_sec_atmosphere,
                s.settings_item_anti_aliasing,
                s.top_bar_scene_label,
                s.top_bar_debug_panel,
                s.inspector_section_diagnostics,
                s.inspector_section_scenes,
                s.inspector_section_rendering,
                s.inspector_section_navigation,
                s.inspector_section_updates,
            ] {
                assert!(!value.is_empty(), "empty localized value for {locale:?}");
            }
            let tier_desc = s.fmt_settings_desc_quality_tier(2048);
            assert!(tier_desc.contains("2048"));
            if locale != Locale::EnUs {
                assert_ne!(dbg.title, en.debug_panel_title);
                assert_ne!(dbg.beauty, en.debug_panel_beauty);
                assert_ne!(dbg.layers, en.debug_panel_layers);
                assert_ne!(s.settings_sec_rendering, en.settings_sec_rendering);
                assert_ne!(s.top_bar_scene_label, en.top_bar_scene_label);
            }
        }
    }

    #[test]
    fn user_visible_copy_contains_zero_internal_codenames() {
        let forbidden = ["R1", "R2", "R3", "R5", "LookDev", "GTAO", "AABB"];
        let contains_forbidden = |text: &str| -> Option<&'static str> {
            let upper = text.to_ascii_uppercase();
            forbidden
                .iter()
                .copied()
                .find(|token| upper.contains(&token.to_ascii_uppercase()))
        };

        let default_tb = unbound_3d_ui::Viewport3DToolbarLabels::default();
        assert_eq!(contains_forbidden(default_tb.aabb), None);
        let default_dbg = unbound_3d_ui::Viewport3DDebugInspectorLabels::default();
        assert_eq!(contains_forbidden(default_dbg.title), None);

        for preset in crate::scenes::GeometryPreset::ALL {
            assert_eq!(
                contains_forbidden(preset.label()),
                None,
                "preset fallback label leaked codename: {}",
                preset.label()
            );
        }

        for locale in Locale::ALL {
            let s = SandboxStrings::for_locale(locale);
            let strings_to_check = [
                s.app_title,
                s.viewport_alt,
                s.preset_torus_knot,
                s.preset_uv_sphere,
                s.preset_beveled_cube,
                s.preset_lookdev_r1,
                s.preset_lookdev_r2,
                s.preset_mixed_style_lookdev,
                s.tb_aabb,
                s.settings_module_viewport_3d,
                s.settings_module_viewport_3d_desc,
                s.settings_item_quality_tier,
                s.settings_item_shadows,
                s.settings_item_ground_grid,
                s.settings_item_aabb,
                s.settings_item_up_axis,
                s.settings_item_nav_preset,
                s.settings_item_turntable,
                s.settings_item_debug_inspector,
                s.settings_item_mixed_lookdev,
                s.settings_item_anti_aliasing,
                s.settings_item_r2_gtao,
                s.settings_item_r2_height_fog,
                s.settings_item_r2_refraction,
                s.settings_item_r2_motion_vectors,
                s.settings_item_r2_aa_off,
                s.settings_item_r2_aa_fxaa,
                s.settings_item_r2_aa_smaa,
                s.settings_desc_shadows,
                s.settings_desc_ground_grid,
                s.settings_desc_aabb,
                s.settings_desc_up_axis,
                s.settings_desc_nav_preset,
                s.settings_desc_turntable,
                s.settings_desc_debug_inspector,
                s.settings_desc_mixed_lookdev,
                s.settings_desc_anti_aliasing,
                s.settings_desc_r2_gtao,
                s.settings_desc_r2_height_fog,
                s.settings_desc_r2_refraction,
                s.settings_desc_r2_motion_vectors,
                s.debug_panel_title,
                s.debug_panel_pass_buffer,
                s.debug_panel_beauty,
                s.debug_panel_layers,
                s.debug_layer_pbr_colonnade,
                s.debug_layer_toon_face,
                s.debug_layer_toon_cloth,
                s.debug_layer_extra,
            ];
            for text in strings_to_check {
                assert_eq!(
                    contains_forbidden(text),
                    None,
                    "codename leaked in {locale:?}: {text}"
                );
            }
        }
    }
}
