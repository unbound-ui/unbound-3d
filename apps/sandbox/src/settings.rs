use std::path::PathBuf;
use std::sync::Arc;

use unbound_3d_core::{AntiAliasingMode, RenderQualityTier, UpAxis};
use unbound_3d_ui::Viewport3DNavigationPreset;
use unbound_app::mix_key;
use unbound_app::prelude::{AppContext, Rect, ThemeKind};
use unbound_i18n::{Locale, global_locale, set_global_locale};
use unbound_settings::{
    BuiltinSettingsModule, LocalizedText, MigrationPipeline, SettingsEvent,
    SettingsModuleDescriptor, SettingsModuleId, SettingsRegistry, SettingsRenderHooks,
    SettingsStore, SettingsViewConfig, StandardDesktopCapabilities, resolve_locale_tag_with_system,
    store_resolved_locale, store_resolved_locale_with_system, store_theme_preference,
};
use unbound_ui::prelude::ThemePreference;
use unbound_ui::settings::{
    DebounceConfig, FileSettingsPersistence, InMemorySettingsPersistence, SettingsCardGroup,
    SettingsController, SettingsIconSlot, SettingsPage, WriteUrgency,
};
use unbound_widgets::{FluentIcon, SegmentedDesc, SwitchDesc};

use crate::i18n::SandboxStrings;
use crate::scenes::LookDevSunPreset;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LookDevR1Settings {
    pub sky_enabled: bool,

    pub sun_preset: LookDevSunPreset,

    pub bloom_enabled: bool,

    pub local_lights_enabled: bool,
}

impl Default for LookDevR1Settings {
    fn default() -> Self {
        Self {
            sky_enabled: true,
            sun_preset: LookDevSunPreset::Noon,
            bloom_enabled: true,
            local_lights_enabled: true,
        }
    }
}

pub const SETTINGS_MODULE_VIEWPORT_3D: &str = "viewport_3d";

const NODE_SETTINGS_VP_SEC_RENDERING: u64 = 52_100;
const NODE_SETTINGS_VP_GRP_RENDERING: u64 = 52_101;
const NODE_SETTINGS_VP_SEC_VIEWPORT: u64 = 52_110;
const NODE_SETTINGS_VP_GRP_VIEWPORT: u64 = 52_111;
const NODE_SETTINGS_VP_SEC_CAMERA: u64 = 52_120;
const NODE_SETTINGS_VP_GRP_CAMERA: u64 = 52_121;
const NODE_SETTINGS_VP_SEC_ATMOSPHERE: u64 = 52_130;
const NODE_SETTINGS_VP_GRP_ATMOSPHERE: u64 = 52_131;

pub const CARD_SETTINGS_VP_QUALITY: u64 = 52_200;
pub const CARD_SETTINGS_VP_SHADOWS: u64 = 52_201;
pub const CARD_SETTINGS_VP_MIXED_LOOKDEV: u64 = 52_202;
pub const CARD_SETTINGS_VP_GRID: u64 = 52_210;
pub const CARD_SETTINGS_VP_AABB: u64 = 52_211;
pub const CARD_SETTINGS_VP_UP_AXIS: u64 = 52_212;
pub const CARD_SETTINGS_VP_DEBUG_INSPECTOR: u64 = 52_213;
pub const CARD_SETTINGS_VP_NAV_PRESET: u64 = 52_220;
pub const CARD_SETTINGS_VP_TURNTABLE: u64 = 52_221;
pub const CARD_SETTINGS_VP_AA_MODE: u64 = 52_230;
pub const CARD_SETTINGS_VP_R2_GTAO: u64 = 52_231;
pub const CARD_SETTINGS_VP_R2_HEIGHT_FOG: u64 = 52_232;
pub const CARD_SETTINGS_VP_R2_REFRACTION: u64 = 52_233;
pub const CARD_SETTINGS_VP_R2_MOTION_VECTORS: u64 = 52_234;

#[must_use]
pub fn settings_card_control_key(card_key: u64) -> u64 {
    mix_key(card_key, 0xca2d_c721)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Viewport3DSettingsSnapshot {
    pub quality_tier: RenderQualityTier,

    pub shadows_enabled: bool,

    pub shadow_resolution: u32,

    pub show_grid: bool,

    pub show_aabb: bool,

    pub up_axis: UpAxis,

    pub nav_preset: Viewport3DNavigationPreset,

    pub turntable_enabled: bool,

    pub show_debug_inspector: bool,

    pub mixed_style_lookdev: bool,

    pub lookdev_r2: crate::lookdev_r2::LookDevR2Settings,
}

pub struct ShowcaseSettings {
    controller: SettingsController,

    pub last_theme_preference: ThemePreference,
}

impl ShowcaseSettings {
    #[must_use]
    pub fn new_in_memory() -> Self {
        let store = SettingsStore::default();
        let backend = Arc::new(InMemorySettingsPersistence::new());
        let mut controller = SettingsController::new(store, backend);
        Self::configure_registry(controller.registry_mut());
        let last_theme_preference = store_theme_preference(controller.store());
        Self {
            controller,
            last_theme_preference,
        }
    }

    #[must_use]
    pub fn new_persistent() -> Self {
        Self::new_from_path(default_settings_file_path())
    }

    #[must_use]
    pub fn new_from_path(path: PathBuf) -> Self {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        let pipeline = MigrationPipeline::new(1);
        let mut controller = match SettingsController::load_from_file(
            FileSettingsPersistence::new(&path),
            &pipeline,
            DebounceConfig::default(),
        ) {
            Ok((controller, _)) => controller,
            Err(err) => {
                eprintln!(
                    "unbound-3d-sandbox: settings load fallback to defaults ({}): {err}",
                    path.display()
                );
                let fallback_backend = Arc::new(FileSettingsPersistence::new(&path));
                SettingsController::new(SettingsStore::default(), fallback_backend)
            }
        };
        Self::configure_registry(controller.registry_mut());
        let last_theme_preference = store_theme_preference(controller.store());
        Self {
            controller,
            last_theme_preference,
        }
    }

    fn configure_registry(registry: &mut SettingsRegistry) {
        let mut preset =
            SettingsRegistry::with_standard_desktop_preset(&StandardDesktopCapabilities::minimal());
        let mut title = LocalizedText::new(
            SandboxStrings::for_locale(Locale::EnUs).settings_module_viewport_3d,
        );
        let mut desc = LocalizedText::new(
            SandboxStrings::for_locale(Locale::EnUs).settings_module_viewport_3d_desc,
        );
        for locale in Locale::ALL {
            let tag = locale_bcp47_tag(locale);
            let strings = SandboxStrings::for_locale(locale);
            title = title.with_translation(tag, strings.settings_module_viewport_3d);
            desc = desc.with_translation(tag, strings.settings_module_viewport_3d_desc);
        }
        let vp_module = SettingsModuleDescriptor::new(
            SettingsModuleId::Custom(SETTINGS_MODULE_VIEWPORT_3D.to_owned()),
            title,
            desc,
            FluentIcon::Layers,
        );
        preset.register_module(vp_module);
        *registry = preset;
    }

    #[must_use]
    pub fn controller(&self) -> &SettingsController {
        &self.controller
    }

    #[must_use]
    pub fn controller_mut(&mut self) -> &mut SettingsController {
        &mut self.controller
    }

    #[must_use]
    pub fn theme_preference(&self) -> ThemePreference {
        store_theme_preference(self.controller.store())
    }

    #[must_use]
    pub fn locale(&self) -> Locale {
        store_resolved_locale(self.controller.store())
    }

    #[must_use]
    pub fn locale_with_system(&self, system_locale: Locale) -> Locale {
        store_resolved_locale_with_system(self.controller.store(), system_locale)
    }

    pub fn sync_global_locale(&self) -> Locale {
        let locale = self.locale();
        if global_locale() != locale {
            set_global_locale(locale);
        }
        locale
    }

    #[must_use]
    pub fn initial_window_title(&self) -> &'static str {
        SandboxStrings::for_locale(self.locale()).app_title
    }

    #[must_use]
    pub fn initial_window_title_with_system(&self, system_locale: Locale) -> &'static str {
        SandboxStrings::for_locale(self.locale_with_system(system_locale)).app_title
    }

    pub fn cycle_theme(&mut self, ctx: &mut AppContext) -> ThemePreference {
        let next = match self.theme_preference() {
            ThemePreference::System => ThemePreference::Light,
            ThemePreference::Light => ThemePreference::Dark,
            ThemePreference::Dark | ThemePreference::HighContrast => ThemePreference::System,
        };
        self.set_theme_preference(next, ctx);
        next
    }

    pub fn set_theme_preference(&mut self, pref: ThemePreference, ctx: &mut AppContext) {
        self.controller
            .handle_settings_event(&SettingsEvent::ThemeChanged(pref), WriteUrgency::Immediate);
        self.last_theme_preference = pref;
        let system_dark = ctx.theme() == ThemeKind::Dark;
        ctx.set_theme(resolve_theme_kind(pref, system_dark));
    }

    pub fn cycle_locale(&mut self, ctx: &mut AppContext) -> Locale {
        let current = self.locale();
        let idx = Locale::ALL.iter().position(|&l| l == current).unwrap_or(0);
        let next = Locale::ALL
            .get((idx + 1) % Locale::ALL.len())
            .copied()
            .unwrap_or(Locale::EnUs);
        self.set_locale(next, ctx);
        next
    }

    pub fn set_locale(&mut self, locale: Locale, ctx: &mut AppContext) {
        let tag = locale_bcp47_tag(locale);
        self.controller.handle_settings_event(
            &SettingsEvent::LocaleChanged(tag.to_owned()),
            WriteUrgency::Immediate,
        );
        set_global_locale(locale);
        ctx.set_locale(tag);
    }

    pub fn navigate_to_updates(&mut self) {
        self.controller.view_state_mut().navigate_to(
            SettingsModuleId::Builtin(BuiltinSettingsModule::Updates),
            None,
        );
    }

    #[must_use]
    pub fn is_on_updates_page(&self) -> bool {
        self.controller.view_state().active_module
            == SettingsModuleId::Builtin(BuiltinSettingsModule::Updates)
    }

    pub fn apply_to_context(&mut self, ctx: &mut AppContext) {
        let locale = self.sync_global_locale();
        let pref = self.theme_preference();
        self.last_theme_preference = pref;
        let system_dark = ctx.theme() == ThemeKind::Dark;
        ctx.set_theme(resolve_theme_kind(pref, system_dark));
        ctx.set_locale(locale_bcp47_tag(locale));
        let system_accent = ctx.system_accent();
        self.controller
            .apply_to_context(ctx, system_dark, system_accent);
    }

    pub fn flush(&mut self) {
        let _ = self.controller.flush();
    }

    #[must_use]
    pub fn view_config(&self, ctx_system_dark: bool) -> SettingsViewConfig<'static> {
        SettingsViewConfig {
            locale: self.locale(),
            system_dark: ctx_system_dark,
            ..SettingsViewConfig::default()
        }
    }
}

#[must_use]
pub const fn locale_bcp47_tag(locale: Locale) -> &'static str {
    match locale {
        Locale::EnUs => "en-US",
        Locale::ZhCn => "zh-CN",
        Locale::ZhTw => "zh-TW",
        Locale::JaJp => "ja-JP",
        Locale::KoKr => "ko-KR",
        Locale::DeDe => "de-DE",
        Locale::FrFr => "fr-FR",
    }
}

#[must_use]
pub fn parse_locale_tag(tag: &str) -> Locale {
    resolve_locale_tag_with_system(tag, Locale::EnUs)
}

#[must_use]
pub fn resolve_initial_window_title(locale_tag: &str, system_locale: Locale) -> &'static str {
    let locale = resolve_locale_tag_with_system(locale_tag, system_locale);
    SandboxStrings::for_locale(locale).app_title
}

#[must_use]
pub const fn resolve_theme_kind(pref: ThemePreference, system_dark: bool) -> ThemeKind {
    match pref {
        ThemePreference::Light => ThemeKind::Light,
        ThemePreference::Dark => ThemeKind::Dark,
        ThemePreference::HighContrast => ThemeKind::HighContrast,
        ThemePreference::System => {
            if system_dark {
                ThemeKind::Dark
            } else {
                ThemeKind::Light
            }
        }
    }
}

fn env_non_empty_abs_path(var: &str) -> Option<PathBuf> {
    std::env::var_os(var)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
}

fn resolve_settings_file_path(primary: Option<PathBuf>, fallback_base: PathBuf) -> PathBuf {
    let base = primary
        .filter(|path| !path.as_os_str().is_empty() && path.is_absolute())
        .unwrap_or(fallback_base);
    base.join("unbound-3d-showcase").join("settings.toml")
}

fn default_settings_file_path() -> PathBuf {
    #[cfg(target_os = "windows")]
    let primary = env_non_empty_abs_path("APPDATA");
    #[cfg(not(target_os = "windows"))]
    let primary = env_non_empty_abs_path("XDG_CONFIG_HOME")
        .or_else(|| env_non_empty_abs_path("HOME").map(|h| h.join(".config")));
    resolve_settings_file_path(primary, std::env::temp_dir())
}

fn emit_viewport_segmented_card(
    group: &mut SettingsCardGroup<'_, '_>,
    card_key: u64,
    icon_slot: SettingsIconSlot,
    title: impl Into<String>,
    subtitle: impl Into<String>,
    options: &[&str],
    selected: usize,
) {
    let control_key = settings_card_control_key(card_key);
    group.card(card_key, icon_slot, title, subtitle, move |ui, _| {
        let desc = SegmentedDesc::new(Rect::ZERO, options).with_selected(selected);
        ui.segmented(control_key, desc);
    });
}

fn emit_viewport_toggle_card(
    group: &mut SettingsCardGroup<'_, '_>,
    card_key: u64,
    icon_slot: SettingsIconSlot,
    title: impl Into<String>,
    subtitle: impl Into<String>,
    checked: bool,
) {
    let control_key = settings_card_control_key(card_key);
    group.toggle_card(card_key, icon_slot, title, subtitle, move |ui, _| {
        let (on_label, off_label) = match ui.ctx.locale {
            Locale::ZhCn | Locale::ZhTw => ("开", "关"),
            Locale::JaJp => ("オン", "オフ"),
            Locale::KoKr => ("켬", "끔"),
            Locale::DeDe => ("Ein", "Aus"),
            Locale::FrFr => ("Activé", "Désactivé"),
            Locale::EnUs => ("On", "Off"),
        };
        let desc = SwitchDesc::new(Rect::ZERO, "")
            .with_on(checked)
            .with_state_labels(on_label, off_label);
        ui.switch(control_key, desc);
    });
}

pub struct Viewport3DSettingsHooks {
    pub snapshot: Viewport3DSettingsSnapshot,

    pub locale: Locale,
}

impl SettingsRenderHooks for Viewport3DSettingsHooks {
    fn render_custom_module(
        &mut self,
        page: &mut SettingsPage<'_, '_>,
        custom_id: &str,
        _subpage: Option<&str>,
        _store: &SettingsStore,
    ) {
        if custom_id != SETTINGS_MODULE_VIEWPORT_3D {
            return;
        }
        let strings = SandboxStrings::for_locale(self.locale);
        let snap = self.snapshot;

        let quality_idx = match snap.quality_tier {
            RenderQualityTier::Preview => 0,
            RenderQualityTier::Studio => 1,
            RenderQualityTier::Ultra => 2,
        };
        let quality_subtitle = if snap.shadows_enabled && snap.shadow_resolution > 0 {
            strings.fmt_settings_desc_quality_tier(snap.shadow_resolution)
        } else {
            String::from(strings.settings_desc_quality_tier_off)
        };

        page.section(
            NODE_SETTINGS_VP_SEC_RENDERING,
            strings.settings_sec_rendering,
            |sec| {
                sec.card_group(NODE_SETTINGS_VP_GRP_RENDERING, |group| {
                    emit_viewport_segmented_card(
                        group,
                        CARD_SETTINGS_VP_QUALITY,
                        SettingsIconSlot::fluent(FluentIcon::Sparkles),
                        strings.settings_item_quality_tier,
                        quality_subtitle,
                        &[
                            strings.quality_preview,
                            strings.quality_studio,
                            strings.quality_ultra,
                        ],
                        quality_idx,
                    );
                    emit_viewport_toggle_card(
                        group,
                        CARD_SETTINGS_VP_SHADOWS,
                        SettingsIconSlot::fluent(FluentIcon::Sun),
                        strings.settings_item_shadows,
                        strings.settings_desc_shadows,
                        snap.shadows_enabled,
                    );
                    emit_viewport_toggle_card(
                        group,
                        CARD_SETTINGS_VP_MIXED_LOOKDEV,
                        SettingsIconSlot::fluent(FluentIcon::Palette),
                        strings.settings_item_mixed_lookdev,
                        strings.settings_desc_mixed_lookdev,
                        snap.mixed_style_lookdev,
                    );
                });
            },
        );

        let up_axis_idx = match snap.up_axis {
            UpAxis::YUp => 0,
            UpAxis::ZUp => 1,
        };
        page.section(
            NODE_SETTINGS_VP_SEC_VIEWPORT,
            strings.settings_sec_viewport,
            |sec| {
                sec.card_group(NODE_SETTINGS_VP_GRP_VIEWPORT, |group| {
                    emit_viewport_toggle_card(
                        group,
                        CARD_SETTINGS_VP_GRID,
                        SettingsIconSlot::fluent(FluentIcon::Grid),
                        strings.settings_item_ground_grid,
                        strings.settings_desc_ground_grid,
                        snap.show_grid,
                    );
                    emit_viewport_toggle_card(
                        group,
                        CARD_SETTINGS_VP_AABB,
                        SettingsIconSlot::fluent(FluentIcon::Square),
                        strings.settings_item_aabb,
                        strings.settings_desc_aabb,
                        snap.show_aabb,
                    );
                    emit_viewport_segmented_card(
                        group,
                        CARD_SETTINGS_VP_UP_AXIS,
                        SettingsIconSlot::fluent(FluentIcon::ArrowUp),
                        strings.settings_item_up_axis,
                        strings.settings_desc_up_axis,
                        &[strings.cam_y_up, strings.cam_z_up],
                        up_axis_idx,
                    );
                    emit_viewport_toggle_card(
                        group,
                        CARD_SETTINGS_VP_DEBUG_INSPECTOR,
                        SettingsIconSlot::fluent(FluentIcon::Inspect),
                        strings.settings_item_debug_inspector,
                        strings.settings_desc_debug_inspector,
                        snap.show_debug_inspector,
                    );
                });
            },
        );

        let nav_idx = match snap.nav_preset {
            Viewport3DNavigationPreset::Standard => 0,
            Viewport3DNavigationPreset::Blender => 1,
            Viewport3DNavigationPreset::Maya => 2,
        };
        page.section(
            NODE_SETTINGS_VP_SEC_CAMERA,
            strings.settings_sec_camera,
            |sec| {
                sec.card_group(NODE_SETTINGS_VP_GRP_CAMERA, |group| {
                    emit_viewport_segmented_card(
                        group,
                        CARD_SETTINGS_VP_NAV_PRESET,
                        SettingsIconSlot::fluent(FluentIcon::Sliders),
                        strings.settings_item_nav_preset,
                        strings.settings_desc_nav_preset,
                        &[
                            strings.nav_preset_label(Viewport3DNavigationPreset::Standard),
                            strings.nav_preset_label(Viewport3DNavigationPreset::Blender),
                            strings.nav_preset_label(Viewport3DNavigationPreset::Maya),
                        ],
                        nav_idx,
                    );
                    emit_viewport_toggle_card(
                        group,
                        CARD_SETTINGS_VP_TURNTABLE,
                        SettingsIconSlot::fluent(FluentIcon::RotateCw),
                        strings.settings_item_turntable,
                        strings.settings_desc_turntable,
                        snap.turntable_enabled,
                    );
                });
            },
        );

        let aa_idx = match snap.lookdev_r2.aa_mode {
            AntiAliasingMode::Off => 0,
            AntiAliasingMode::Fxaa => 1,
            AntiAliasingMode::Smaa | AntiAliasingMode::Taa => 2,
        };
        page.section(
            NODE_SETTINGS_VP_SEC_ATMOSPHERE,
            strings.settings_sec_atmosphere,
            |sec| {
                sec.card_group(NODE_SETTINGS_VP_GRP_ATMOSPHERE, |group| {
                    emit_viewport_segmented_card(
                        group,
                        CARD_SETTINGS_VP_AA_MODE,
                        SettingsIconSlot::fluent(FluentIcon::ViewOptions),
                        strings.settings_item_anti_aliasing,
                        strings.settings_desc_anti_aliasing,
                        &[
                            strings.settings_item_r2_aa_off,
                            strings.settings_item_r2_aa_fxaa,
                            strings.settings_item_r2_aa_smaa,
                        ],
                        aa_idx,
                    );
                    emit_viewport_toggle_card(
                        group,
                        CARD_SETTINGS_VP_R2_GTAO,
                        SettingsIconSlot::fluent(FluentIcon::Eye),
                        strings.settings_item_r2_gtao,
                        strings.settings_desc_r2_gtao,
                        snap.lookdev_r2.gtao_enabled,
                    );
                    emit_viewport_toggle_card(
                        group,
                        CARD_SETTINGS_VP_R2_HEIGHT_FOG,
                        SettingsIconSlot::fluent(FluentIcon::Cloud),
                        strings.settings_item_r2_height_fog,
                        strings.settings_desc_r2_height_fog,
                        snap.lookdev_r2.height_fog_enabled,
                    );
                    emit_viewport_toggle_card(
                        group,
                        CARD_SETTINGS_VP_R2_REFRACTION,
                        SettingsIconSlot::fluent(FluentIcon::Layers),
                        strings.settings_item_r2_refraction,
                        strings.settings_desc_r2_refraction,
                        snap.lookdev_r2.refraction_enabled,
                    );
                    emit_viewport_toggle_card(
                        group,
                        CARD_SETTINGS_VP_R2_MOTION_VECTORS,
                        SettingsIconSlot::fluent(FluentIcon::Pulse),
                        strings.settings_item_r2_motion_vectors,
                        strings.settings_desc_r2_motion_vectors,
                        snap.lookdev_r2.motion_vectors_enabled,
                    );
                });
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use unbound_app::prelude::Vec2;

    #[test]
    fn settings_controller_registers_viewport_3d_module_and_updates_navigation() {
        let mut settings = ShowcaseSettings::new_in_memory();
        let has_viewport_3d = settings
            .controller()
            .registry()
            .modules()
            .iter()
            .any(|m| m.id == SettingsModuleId::Custom(SETTINGS_MODULE_VIEWPORT_3D.to_owned()));
        assert!(
            has_viewport_3d,
            "registry must expose custom viewport_3d module"
        );

        let has_updates = settings
            .controller()
            .registry()
            .modules()
            .iter()
            .any(|m| m.id == SettingsModuleId::Builtin(BuiltinSettingsModule::Updates));
        assert!(
            has_updates,
            "minimal desktop preset must expose Updates module"
        );

        assert!(!settings.is_on_updates_page());
        settings.navigate_to_updates();
        assert!(settings.is_on_updates_page());
    }

    #[test]
    fn settings_registry_exposes_all_eight_locale_options() {
        let settings = ShowcaseSettings::new_in_memory();
        let locales = settings.controller().registry().locales();
        assert_eq!(
            locales.len(),
            8,
            "language picker must expose auto plus all 7 supported locales"
        );
        assert_eq!(locales[0].tag, "auto");
        for locale in Locale::ALL {
            let tag = locale_bcp47_tag(locale);
            assert!(
                locales.iter().any(|opt| opt.tag == tag),
                "missing locale option {tag} in settings registry"
            );
        }
    }

    #[test]
    fn auto_locale_resolves_to_zh_cn_on_zh_cn_system() {
        let mut settings = ShowcaseSettings::new_in_memory();
        assert_eq!(
            settings.controller().store().builtin().language.locale,
            "auto"
        );
        assert_eq!(settings.locale_with_system(Locale::ZhCn), Locale::ZhCn);
        assert_eq!(settings.locale_with_system(Locale::EnUs), Locale::EnUs);
        assert_eq!(
            resolve_locale_tag_with_system("auto", Locale::ZhCn),
            Locale::ZhCn
        );

        settings.controller_mut().handle_settings_event(
            &SettingsEvent::LocaleChanged("ja-JP".to_owned()),
            WriteUrgency::Immediate,
        );
        assert_eq!(settings.locale_with_system(Locale::ZhCn), Locale::JaJp);
    }

    #[test]
    fn theme_and_locale_preferences_roundtrip() {
        let mut settings = ShowcaseSettings::new_in_memory();
        let mut ctx = AppContext::new(Vec2::new(1280.0, 800.0));

        let initial_theme = settings.theme_preference();
        let next_theme = settings.cycle_theme(&mut ctx);
        assert_ne!(next_theme, initial_theme);
        assert_eq!(settings.theme_preference(), next_theme);

        settings.set_locale(Locale::ZhCn, &mut ctx);
        assert_eq!(settings.locale(), Locale::ZhCn);
        assert_eq!(global_locale(), Locale::ZhCn);

        settings.set_locale(Locale::EnUs, &mut ctx);
        assert_eq!(settings.locale(), Locale::EnUs);
    }

    #[test]
    fn parse_locale_tag_handles_case_whitespace_underscores_and_unknown() {
        assert_eq!(parse_locale_tag("  ZH-cn  "), Locale::ZhCn);
        assert_eq!(parse_locale_tag("zh_CN"), Locale::ZhCn);
        assert_eq!(parse_locale_tag("zh_TW"), Locale::ZhTw);
        assert_eq!(parse_locale_tag("JA_jp"), Locale::JaJp);
        assert_eq!(parse_locale_tag("ko-KR"), Locale::KoKr);
        assert_eq!(parse_locale_tag("DE"), Locale::DeDe);
        assert_eq!(parse_locale_tag("fr_FR"), Locale::FrFr);
        assert_eq!(parse_locale_tag(""), Locale::EnUs);
        assert_eq!(parse_locale_tag("unknown-XX"), Locale::EnUs);
    }

    #[test]
    fn resolve_settings_file_path_rejects_empty_and_relative_env_paths() {
        let fallback = std::env::temp_dir();
        let from_empty = resolve_settings_file_path(Some(PathBuf::new()), fallback.clone());
        assert_eq!(
            from_empty,
            fallback.join("unbound-3d-showcase").join("settings.toml")
        );

        let from_relative =
            resolve_settings_file_path(Some(PathBuf::from("relative/config")), fallback.clone());
        assert_eq!(
            from_relative,
            fallback.join("unbound-3d-showcase").join("settings.toml")
        );
    }

    #[test]
    fn corrupt_settings_file_falls_back_gracefully_without_panicking() {
        let unique = format!(
            "u3d-sandbox-corrupt-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        );
        let dir = std::env::temp_dir().join(unique);
        let _ = std::fs::create_dir_all(&dir);
        let corrupt_file = dir.join("settings.toml");
        let _ = std::fs::write(&corrupt_file, "[[[not valid toml = ???\0\n");

        let settings = ShowcaseSettings::new_from_path(corrupt_file);
        assert_eq!(settings.locale_with_system(Locale::EnUs), Locale::EnUs);
        assert_eq!(settings.locale_with_system(Locale::ZhCn), Locale::ZhCn);
        assert!(
            settings
                .controller()
                .registry()
                .modules()
                .iter()
                .any(|m| m.id == SettingsModuleId::Custom(SETTINGS_MODULE_VIEWPORT_3D.to_owned()))
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn initial_window_title_respects_auto_system_locale_and_explicit_override() {
        let zh_title = SandboxStrings::for_locale(Locale::ZhCn).app_title;
        let en_title = SandboxStrings::for_locale(Locale::EnUs).app_title;
        assert_ne!(zh_title, en_title);

        assert_eq!(resolve_initial_window_title("auto", Locale::ZhCn), zh_title);
        assert_eq!(
            resolve_initial_window_title("en-US", Locale::ZhCn),
            en_title
        );

        let mut settings = ShowcaseSettings::new_in_memory();
        assert_eq!(
            settings.controller().store().builtin().language.locale,
            "auto"
        );
        assert_eq!(
            settings.initial_window_title_with_system(Locale::ZhCn),
            zh_title
        );
        assert_ne!(
            settings.initial_window_title_with_system(Locale::ZhCn),
            "Unbound 3D Official Showcase"
        );

        settings.controller_mut().handle_settings_event(
            &SettingsEvent::LocaleChanged("en-US".to_owned()),
            WriteUrgency::Immediate,
        );
        assert_eq!(
            settings.initial_window_title_with_system(Locale::ZhCn),
            "Unbound 3D Official Showcase"
        );
        assert_eq!(settings.sync_global_locale(), Locale::EnUs);
        assert_eq!(global_locale(), Locale::EnUs);
    }
}
