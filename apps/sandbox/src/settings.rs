use std::path::PathBuf;
use std::sync::Arc;

use unbound_3d_core::{RenderQualityTier, UpAxis};
use unbound_3d_ui::Viewport3DNavigationPreset;
use unbound_app::prelude::{
    AppContext, ButtonDesc, ButtonVariant, Dim, RawNodeDesc, Rect, ThemeKind,
};
use unbound_i18n::{Locale, global_locale, set_global_locale};
use unbound_settings::{
    BuiltinSettingsModule, LocalizedText, MigrationPipeline, SettingsEvent,
    SettingsModuleDescriptor, SettingsModuleId, SettingsRegistry, SettingsRenderHooks,
    SettingsStore, SettingsViewConfig, StandardDesktopCapabilities, store_theme_preference,
};
use unbound_ui::prelude::ThemePreference;
use unbound_ui::settings::{
    DebounceConfig, FileSettingsPersistence, InMemorySettingsPersistence, SettingsController,
    SettingsPage, WriteUrgency,
};
use unbound_widgets::FluentIcon;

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

pub const BTN_SETTINGS_VP_QUALITY_PREVIEW: u64 = 52_001;
pub const BTN_SETTINGS_VP_QUALITY_STUDIO: u64 = 52_002;
pub const BTN_SETTINGS_VP_QUALITY_ULTRA: u64 = 52_003;
pub const BTN_SETTINGS_VP_SHADOWS: u64 = 52_010;
pub const BTN_SETTINGS_VP_GRID: u64 = 52_011;
pub const BTN_SETTINGS_VP_AABB: u64 = 52_012;
pub const BTN_SETTINGS_VP_UP_AXIS: u64 = 52_013;
pub const BTN_SETTINGS_VP_NAV_STANDARD: u64 = 52_020;
pub const BTN_SETTINGS_VP_NAV_BLENDER: u64 = 52_021;
pub const BTN_SETTINGS_VP_NAV_MAYA: u64 = 52_022;
pub const BTN_SETTINGS_VP_TURNTABLE: u64 = 52_030;
pub const BTN_SETTINGS_VP_DEBUG_INSPECTOR: u64 = 52_031;
pub const BTN_SETTINGS_VP_MIXED_LOOKDEV: u64 = 52_032;
pub const BTN_SETTINGS_VP_R2_GTAO: u64 = 52_040;
pub const BTN_SETTINGS_VP_R2_HEIGHT_FOG: u64 = 52_041;
pub const BTN_SETTINGS_VP_R2_REFRACTION: u64 = 52_042;
pub const BTN_SETTINGS_VP_R2_MOTION_VECTORS: u64 = 52_043;
pub const BTN_SETTINGS_VP_R2_AA_OFF: u64 = 52_044;
pub const BTN_SETTINGS_VP_R2_AA_FXAA: u64 = 52_045;
pub const BTN_SETTINGS_VP_R2_AA_SMAA: u64 = 52_046;

const NODE_SETTINGS_VP_SECTION: u64 = 52_100;
const NODE_SETTINGS_VP_QUALITY_ROW: u64 = 52_110;
const NODE_SETTINGS_VP_TOGGLES_ROW: u64 = 52_120;
const NODE_SETTINGS_VP_NAV_ROW: u64 = 52_130;
const NODE_SETTINGS_VP_R2_ROW: u64 = 52_140;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Viewport3DSettingsSnapshot {
    pub quality_tier: RenderQualityTier,

    pub shadows_enabled: bool,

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
        parse_locale_tag(&self.controller.store().builtin().language.locale)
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
        let locale = self.locale();
        if global_locale() != locale {
            set_global_locale(locale);
        }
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
    let trimmed = tag.trim();
    if trimmed.eq_ignore_ascii_case("zh-cn")
        || trimmed.eq_ignore_ascii_case("zh_cn")
        || trimmed.eq_ignore_ascii_case("zh-hans")
        || trimmed.eq_ignore_ascii_case("zh")
    {
        Locale::ZhCn
    } else if trimmed.eq_ignore_ascii_case("zh-tw")
        || trimmed.eq_ignore_ascii_case("zh_tw")
        || trimmed.eq_ignore_ascii_case("zh-hant")
        || trimmed.eq_ignore_ascii_case("zh-hk")
        || trimmed.eq_ignore_ascii_case("zh_hk")
    {
        Locale::ZhTw
    } else if trimmed.eq_ignore_ascii_case("ja-jp")
        || trimmed.eq_ignore_ascii_case("ja_jp")
        || trimmed.eq_ignore_ascii_case("ja")
    {
        Locale::JaJp
    } else if trimmed.eq_ignore_ascii_case("ko-kr")
        || trimmed.eq_ignore_ascii_case("ko_kr")
        || trimmed.eq_ignore_ascii_case("ko")
    {
        Locale::KoKr
    } else if trimmed.eq_ignore_ascii_case("de-de")
        || trimmed.eq_ignore_ascii_case("de_de")
        || trimmed.eq_ignore_ascii_case("de")
    {
        Locale::DeDe
    } else if trimmed.eq_ignore_ascii_case("fr-fr")
        || trimmed.eq_ignore_ascii_case("fr_fr")
        || trimmed.eq_ignore_ascii_case("fr")
    {
        Locale::FrFr
    } else {
        Locale::EnUs
    }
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

        page.custom_block(NODE_SETTINGS_VP_SECTION, |ui| {
            let col_desc = RawNodeDesc::container()
                .column()
                .width(Dim::percent(100.0))
                .gap(12.0);
            ui.container(NODE_SETTINGS_VP_SECTION + 1, col_desc, |col| {
                col.text_primary(
                    NODE_SETTINGS_VP_QUALITY_ROW - 1,
                    strings.settings_item_quality_tier,
                    14.0,
                    600,
                );
                col.row_wrap(NODE_SETTINGS_VP_QUALITY_ROW, 8.0, |row| {
                    row.button(
                        BTN_SETTINGS_VP_QUALITY_PREVIEW,
                        ButtonDesc::toggle_button(
                            strings.quality_preview,
                            snap.quality_tier == RenderQualityTier::Preview,
                        ),
                    );
                    row.button(
                        BTN_SETTINGS_VP_QUALITY_STUDIO,
                        ButtonDesc::toggle_button(
                            strings.quality_studio,
                            snap.quality_tier == RenderQualityTier::Studio,
                        ),
                    );
                    row.button(
                        BTN_SETTINGS_VP_QUALITY_ULTRA,
                        ButtonDesc::toggle_button(
                            strings.quality_ultra,
                            snap.quality_tier == RenderQualityTier::Ultra,
                        ),
                    );
                });

                col.text_primary(
                    NODE_SETTINGS_VP_TOGGLES_ROW - 1,
                    strings.settings_module_viewport_3d,
                    14.0,
                    600,
                );
                col.row_wrap(NODE_SETTINGS_VP_TOGGLES_ROW, 8.0, |row| {
                    row.button(
                        BTN_SETTINGS_VP_SHADOWS,
                        ButtonDesc::toggle_button(
                            strings.settings_item_shadows,
                            snap.shadows_enabled,
                        ),
                    );
                    row.button(
                        BTN_SETTINGS_VP_GRID,
                        ButtonDesc::toggle_button(
                            strings.settings_item_ground_grid,
                            snap.show_grid,
                        ),
                    );
                    row.button(
                        BTN_SETTINGS_VP_AABB,
                        ButtonDesc::toggle_button(strings.settings_item_aabb, snap.show_aabb),
                    );
                    row.button(
                        BTN_SETTINGS_VP_UP_AXIS,
                        ButtonDesc::new(
                            Rect::ZERO,
                            match snap.up_axis {
                                UpAxis::YUp => strings.btn_axis_y_up,
                                UpAxis::ZUp => strings.btn_axis_z_up,
                            },
                        )
                        .with_variant(ButtonVariant::Secondary),
                    );
                    row.button(
                        BTN_SETTINGS_VP_TURNTABLE,
                        ButtonDesc::toggle_button(
                            strings.settings_item_turntable,
                            snap.turntable_enabled,
                        ),
                    );
                    row.button(
                        BTN_SETTINGS_VP_DEBUG_INSPECTOR,
                        ButtonDesc::toggle_button(
                            strings.settings_item_debug_inspector,
                            snap.show_debug_inspector,
                        ),
                    );
                    row.button(
                        BTN_SETTINGS_VP_MIXED_LOOKDEV,
                        ButtonDesc::toggle_button(
                            strings.settings_item_mixed_lookdev,
                            snap.mixed_style_lookdev,
                        ),
                    );
                });

                col.row_wrap(NODE_SETTINGS_VP_R2_ROW, 8.0, |row| {
                    row.button(
                        BTN_SETTINGS_VP_R2_GTAO,
                        ButtonDesc::toggle_button(
                            strings.settings_item_r2_gtao,
                            snap.lookdev_r2.gtao_enabled,
                        ),
                    );
                    row.button(
                        BTN_SETTINGS_VP_R2_HEIGHT_FOG,
                        ButtonDesc::toggle_button(
                            strings.settings_item_r2_height_fog,
                            snap.lookdev_r2.height_fog_enabled,
                        ),
                    );
                    row.button(
                        BTN_SETTINGS_VP_R2_REFRACTION,
                        ButtonDesc::toggle_button(
                            strings.settings_item_r2_refraction,
                            snap.lookdev_r2.refraction_enabled,
                        ),
                    );
                    row.button(
                        BTN_SETTINGS_VP_R2_MOTION_VECTORS,
                        ButtonDesc::toggle_button(
                            strings.settings_item_r2_motion_vectors,
                            snap.lookdev_r2.motion_vectors_enabled,
                        ),
                    );
                    row.button(
                        BTN_SETTINGS_VP_R2_AA_OFF,
                        ButtonDesc::toggle_button(
                            strings.settings_item_r2_aa_off,
                            snap.lookdev_r2.aa_mode == unbound_3d_core::AntiAliasingMode::Off,
                        ),
                    );
                    row.button(
                        BTN_SETTINGS_VP_R2_AA_FXAA,
                        ButtonDesc::toggle_button(
                            strings.settings_item_r2_aa_fxaa,
                            snap.lookdev_r2.aa_mode == unbound_3d_core::AntiAliasingMode::Fxaa,
                        ),
                    );
                    row.button(
                        BTN_SETTINGS_VP_R2_AA_SMAA,
                        ButtonDesc::toggle_button(
                            strings.settings_item_r2_aa_smaa,
                            snap.lookdev_r2.aa_mode == unbound_3d_core::AntiAliasingMode::Smaa,
                        ),
                    );
                });

                col.text_primary(
                    NODE_SETTINGS_VP_NAV_ROW - 1,
                    strings.settings_item_nav_preset,
                    14.0,
                    600,
                );
                col.row_wrap(NODE_SETTINGS_VP_NAV_ROW, 8.0, |row| {
                    row.button(
                        BTN_SETTINGS_VP_NAV_STANDARD,
                        ButtonDesc::toggle_button(
                            strings.nav_preset_label(Viewport3DNavigationPreset::Standard),
                            snap.nav_preset == Viewport3DNavigationPreset::Standard,
                        ),
                    );
                    row.button(
                        BTN_SETTINGS_VP_NAV_BLENDER,
                        ButtonDesc::toggle_button(
                            strings.nav_preset_label(Viewport3DNavigationPreset::Blender),
                            snap.nav_preset == Viewport3DNavigationPreset::Blender,
                        ),
                    );
                    row.button(
                        BTN_SETTINGS_VP_NAV_MAYA,
                        ButtonDesc::toggle_button(
                            strings.nav_preset_label(Viewport3DNavigationPreset::Maya),
                            snap.nav_preset == Viewport3DNavigationPreset::Maya,
                        ),
                    );
                });
            });
        });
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
        assert_eq!(settings.locale(), Locale::EnUs);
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
}
