use unbound_app::prelude::{
    AlignX, AlignY, ButtonDesc, ButtonVariant, Dim, RawNodeDesc, Rect, TextCtx, ThemeKind,
    TitleBarSlots, Vec2, ViewBuilder,
};
use unbound_i18n::Locale;
use unbound_text::GlyphQuad;
use unbound_ui::prelude::ThemePreference;
use unbound_widgets::{
    THEME_MODE_TOGGLE_DEFAULT_SIZE, TITLE_BAR_HEIGHT, ThemeModeToggleDesc, TitleBarDesc,
    UpdateBannerAction, UpdateBannerDesc, UpdateBannerLabels, UpdateBannerPartStates,
    UpdateBannerState, UpdateStatusBadgeDesc, UpdateStatusBadgeState, WindowCaptionLabels,
    emit_theme_mode_toggle, emit_update_banner_with_shaper, emit_update_status_badge,
};

use crate::i18n::SandboxStrings;

pub const NODE_TITLE_BAR: u64 = 50_000;
pub const NODE_TITLE_BAR_OVERLAY: u64 = 50_001;
pub const BTN_TITLE_BAR_BACK: u64 = 50_010;
pub const BTN_TITLE_BAR_UPDATE_BADGE: u64 = 50_020;
pub const BTN_TITLE_BAR_THEME: u64 = 50_021;
pub const BTN_TITLE_BAR_LOCALE: u64 = 50_022;
pub const BTN_TITLE_BAR_SETTINGS: u64 = 50_023;
pub const NODE_GLOBAL_UPDATE_BANNER: u64 = 50_100;
pub const UPDATE_BANNER_HEIGHT: f32 = 40.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TitleBarAction {
    BackToViewport,
    OpenUpdateSettings,
    CycleTheme,
    CycleLocale,
    ToggleSettings,
}

impl TitleBarAction {
    #[must_use]
    pub const fn from_node(node: u64) -> Option<Self> {
        match node {
            BTN_TITLE_BAR_BACK => Some(Self::BackToViewport),
            BTN_TITLE_BAR_UPDATE_BADGE => Some(Self::OpenUpdateSettings),
            BTN_TITLE_BAR_THEME => Some(Self::CycleTheme),
            BTN_TITLE_BAR_LOCALE => Some(Self::CycleLocale),
            BTN_TITLE_BAR_SETTINGS => Some(Self::ToggleSettings),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TitleBarRenderParams {
    pub settings_open: bool,
    pub theme_preference: ThemePreference,
    pub resolved_theme: ThemeKind,
    pub locale: Locale,
    pub update_badge: UpdateStatusBadgeState,
}

#[must_use]
pub const fn locale_short_label(locale: Locale) -> &'static str {
    match locale {
        Locale::EnUs => "EN",
        Locale::ZhCn => "ZH",
        Locale::ZhTw => "TW",
        Locale::JaJp => "JA",
        Locale::KoKr => "KO",
        Locale::DeDe => "DE",
        Locale::FrFr => "FR",
    }
}

#[must_use]
pub fn localized_update_badge_a11y(state: UpdateStatusBadgeState, locale: Locale) -> String {
    let strings = SandboxStrings::for_locale(locale);
    match state {
        UpdateStatusBadgeState::Hidden => String::new(),
        UpdateStatusBadgeState::AvailableDot => String::from(strings.a11y_update_available),
        UpdateStatusBadgeState::Downloading {
            progress: Some(p), ..
        } => {
            let pct = (p.clamp(0.0, 1.0) * 100.0).round() as u32;
            strings.fmt_a11y_update_downloading_pct(pct.to_string().as_str())
        }
        UpdateStatusBadgeState::Downloading { progress: None, .. } => {
            String::from(strings.a11y_update_downloading)
        }
        UpdateStatusBadgeState::ReadyToRestart => String::from(strings.a11y_update_ready),
        UpdateStatusBadgeState::Failed => String::from(strings.a11y_update_failed),
    }
}

#[must_use]
pub fn localized_theme_toggle_a11y(
    preference: ThemePreference,
    resolved_theme: ThemeKind,
    locale: Locale,
) -> String {
    let strings = SandboxStrings::for_locale(locale);
    match preference {
        ThemePreference::System => {
            let resolved_label = match resolved_theme {
                ThemeKind::Light => strings.title_bar_theme_light,
                ThemeKind::Dark | ThemeKind::HighContrast => strings.title_bar_theme_dark,
            };
            strings.fmt_a11y_theme_system(resolved_label)
        }
        ThemePreference::Light => String::from(strings.a11y_theme_light),
        ThemePreference::Dark => String::from(strings.a11y_theme_dark),
        ThemePreference::HighContrast => String::from(strings.a11y_theme_high_contrast),
    }
}

pub fn emit_showcase_title_bar(view: &mut ViewBuilder<'_>, params: TitleBarRenderParams) {
    let strings = SandboxStrings::for_locale(params.locale);
    let mut desc = TitleBarDesc::new(strings.app_title)
        .transparent_background(!params.settings_open)
        .caption_labels(
            WindowCaptionLabels::new()
                .minimize(strings.title_bar_win_minimize)
                .maximize(strings.title_bar_win_maximize)
                .restore(strings.title_bar_win_restore)
                .close(strings.title_bar_win_close),
        );
    desc.id = NODE_TITLE_BAR;
    desc.height = TITLE_BAR_HEIGHT;
    desc.show_bottom_divider = params.settings_open;

    let mut slots = TitleBarSlots::default();
    if params.settings_open {
        slots = slots.leading(move |lead| {
            lead.button(
                BTN_TITLE_BAR_BACK,
                ButtonDesc::new(Rect::ZERO, strings.title_bar_back_to_viewport)
                    .compact()
                    .with_variant(ButtonVariant::Subtle),
            );
        });
    }

    let badge_state = params.update_badge;
    let theme_pref = params.theme_preference;
    let resolved_theme = params.resolved_theme;
    let locale = params.locale;
    let locale_label = locale_short_label(locale);
    let settings_label = strings.title_bar_settings;
    let settings_open = params.settings_open;

    slots = slots.actions(move |actions| {
        if badge_state != UpdateStatusBadgeState::Hidden {
            let badge_node = RawNodeDesc::container()
                .width(Dim::px(24.0))
                .height(Dim::px(24.0));
            actions.custom_layout_widget(
                BTN_TITLE_BAR_UPDATE_BADGE,
                badge_node,
                move |emit_ctx, _text_ctx| {
                    let badge_desc = UpdateStatusBadgeDesc::new(emit_ctx.rect, badge_state)
                        .with_compact_dot(true);
                    let mut out = emit_update_status_badge(
                        BTN_TITLE_BAR_UPDATE_BADGE,
                        &badge_desc,
                        emit_ctx.state,
                        &[],
                    );
                    if let Some(a11y) = out.a11y.as_mut() {
                        a11y.label = localized_update_badge_a11y(badge_state, locale);
                    }
                    out
                },
            );
        }

        let theme_node = RawNodeDesc::container()
            .width(Dim::px(THEME_MODE_TOGGLE_DEFAULT_SIZE))
            .height(Dim::px(THEME_MODE_TOGGLE_DEFAULT_SIZE));
        actions.custom_layout_widget(
            BTN_TITLE_BAR_THEME,
            theme_node,
            move |emit_ctx, text_ctx| {
                let mut toggle_desc =
                    ThemeModeToggleDesc::new(theme_pref, resolved_theme).with_show_label(false);
                toggle_desc.state = emit_ctx.state;
                toggle_desc.z = emit_ctx.z_base;
                let mut out = emit_theme_mode_toggle(
                    BTN_TITLE_BAR_THEME,
                    &toggle_desc,
                    emit_ctx.rect,
                    Some(text_ctx),
                );
                if let Some(a11y) = out.a11y.as_mut() {
                    a11y.label = localized_theme_toggle_a11y(theme_pref, resolved_theme, locale);
                }
                out
            },
        );

        actions.button(
            BTN_TITLE_BAR_LOCALE,
            ButtonDesc::new(Rect::ZERO, locale_label)
                .compact()
                .with_variant(ButtonVariant::Subtle),
        );

        actions.button(
            BTN_TITLE_BAR_SETTINGS,
            ButtonDesc::toggle_button(settings_label, settings_open).compact(),
        );
    });

    view.title_bar_custom(desc, slots);
}

pub fn emit_showcase_update_banner(
    view: &mut ViewBuilder<'_>,
    state: UpdateBannerState,
    locale: Locale,
) {
    let labels = UpdateBannerLabels::for_locale(locale);
    let banner_node = RawNodeDesc::container()
        .width(Dim::percent(100.0))
        .height(Dim::px(UPDATE_BANNER_HEIGHT));
    view.custom_layout_widget(
        NODE_GLOBAL_UPDATE_BANNER,
        banner_node,
        move |emit_ctx, text_ctx| {
            let desc =
                UpdateBannerDesc::new(emit_ctx.rect, state.clone()).with_labels(labels.clone());
            let states = UpdateBannerPartStates {
                container: emit_ctx.state,
                ..UpdateBannerPartStates::default()
            };
            emit_update_banner_with_shaper(
                NODE_GLOBAL_UPDATE_BANNER,
                &desc,
                states,
                |text, rect, size| shape_banner_line(text_ctx, text, rect, size),
            )
        },
    );
}

#[must_use]
pub fn hit_test_global_update_banner(
    rect: Rect,
    state: &UpdateBannerState,
    locale: Locale,
    pos: Vec2,
) -> Option<UpdateBannerAction> {
    if !is_valid_rect(rect) || !is_finite_vec2(pos) || !rect_contains_point(rect, pos) {
        return None;
    }
    let desc = UpdateBannerDesc::new(rect, state.clone())
        .with_labels(UpdateBannerLabels::for_locale(locale));
    let layout = desc.layout();
    if rect_contains_point(layout.primary_button_rect, pos) {
        return Some(UpdateBannerAction::Primary);
    }
    if layout
        .secondary_button_rect
        .is_some_and(|secondary| rect_contains_point(secondary, pos))
    {
        return Some(UpdateBannerAction::Secondary);
    }
    if layout
        .dismiss_button_rect
        .is_some_and(|dismiss| rect_contains_point(dismiss, pos))
    {
        return Some(UpdateBannerAction::Dismiss);
    }
    None
}

#[inline]
fn is_finite_vec2(v: Vec2) -> bool {
    v.x.is_finite() && v.y.is_finite()
}

#[inline]
fn is_valid_rect(rect: Rect) -> bool {
    rect.origin.x.is_finite()
        && rect.origin.y.is_finite()
        && rect.size.x.is_finite()
        && rect.size.y.is_finite()
        && rect.size.x > 0.0
        && rect.size.y > 0.0
}

#[inline]
fn rect_contains_point(rect: Rect, pos: Vec2) -> bool {
    if !is_valid_rect(rect) || !is_finite_vec2(pos) {
        return false;
    }
    pos.x >= rect.origin.x
        && pos.x <= rect.origin.x + rect.size.x
        && pos.y >= rect.origin.y
        && pos.y <= rect.origin.y + rect.size.y
}

fn shape_banner_line(
    text_ctx: &mut TextCtx<'_>,
    text: &str,
    rect: Rect,
    font_size: f32,
) -> Vec<GlyphQuad> {
    if !is_valid_rect(rect) || !font_size.is_finite() || font_size <= 0.0 {
        return Vec::new();
    }
    text_ctx.shape_line(text, rect, font_size, 400, AlignX::Left, AlignY::Middle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn title_bar_actions_decode_and_cycle_deterministically() {
        assert_eq!(
            TitleBarAction::from_node(BTN_TITLE_BAR_BACK),
            Some(TitleBarAction::BackToViewport)
        );
        assert_eq!(
            TitleBarAction::from_node(BTN_TITLE_BAR_UPDATE_BADGE),
            Some(TitleBarAction::OpenUpdateSettings)
        );
        assert_eq!(
            TitleBarAction::from_node(BTN_TITLE_BAR_THEME),
            Some(TitleBarAction::CycleTheme)
        );
        assert_eq!(
            TitleBarAction::from_node(BTN_TITLE_BAR_LOCALE),
            Some(TitleBarAction::CycleLocale)
        );
        assert_eq!(
            TitleBarAction::from_node(BTN_TITLE_BAR_SETTINGS),
            Some(TitleBarAction::ToggleSettings)
        );
        assert_eq!(TitleBarAction::from_node(999_999), None);

        for locale in Locale::ALL {
            assert!(!locale_short_label(locale).is_empty());
        }
    }

    #[test]
    fn hit_test_banner_rejects_non_finite_and_degenerate_geometry() {
        let state = UpdateBannerState::ReadyToRestart {
            version: String::from("v0.2.0"),
        };
        let valid_rect = Rect::new(0.0, 32.0, 1280.0, 40.0);

        assert_eq!(
            hit_test_global_update_banner(
                valid_rect,
                &state,
                Locale::EnUs,
                Vec2::new(f32::NAN, 40.0)
            ),
            None
        );
        assert_eq!(
            hit_test_global_update_banner(
                valid_rect,
                &state,
                Locale::EnUs,
                Vec2::new(f32::INFINITY, 40.0)
            ),
            None
        );
        assert_eq!(
            hit_test_global_update_banner(
                Rect::new(0.0, 32.0, 0.0, 40.0),
                &state,
                Locale::EnUs,
                Vec2::new(0.0, 40.0)
            ),
            None
        );
        assert_eq!(
            hit_test_global_update_banner(
                Rect::new(0.0, 32.0, -100.0, 40.0),
                &state,
                Locale::EnUs,
                Vec2::new(10.0, 40.0)
            ),
            None
        );
        assert_eq!(
            hit_test_global_update_banner(
                Rect::new(f32::NAN, 32.0, 1280.0, 40.0),
                &state,
                Locale::EnUs,
                Vec2::new(10.0, 40.0)
            ),
            None
        );
        assert_eq!(
            hit_test_global_update_banner(valid_rect, &state, Locale::EnUs, Vec2::new(10.0, 200.0)),
            None
        );
    }

    #[test]
    fn title_bar_a11y_labels_are_localized_for_all_seven_locales() {
        let badge_states = [
            UpdateStatusBadgeState::AvailableDot,
            UpdateStatusBadgeState::Downloading {
                progress: None,
                phase: 0.0,
            },
            UpdateStatusBadgeState::Downloading {
                progress: Some(0.42),
                phase: 0.5,
            },
            UpdateStatusBadgeState::ReadyToRestart,
            UpdateStatusBadgeState::Failed,
        ];
        for locale in Locale::ALL {
            assert!(localized_update_badge_a11y(UpdateStatusBadgeState::Hidden, locale).is_empty());
            for state in badge_states {
                let label = localized_update_badge_a11y(state, locale);
                assert!(!label.is_empty());
                if locale != Locale::EnUs {
                    assert_ne!(label, "Update available");
                }
            }
            for pref in [
                ThemePreference::System,
                ThemePreference::Light,
                ThemePreference::Dark,
                ThemePreference::HighContrast,
            ] {
                for resolved in [ThemeKind::Light, ThemeKind::Dark] {
                    let label = localized_theme_toggle_a11y(pref, resolved, locale);
                    assert!(!label.is_empty());
                    if locale == Locale::ZhCn {
                        assert!(label.starts_with("主题："));
                    }
                }
            }
        }
    }
}
