use unbound_app::prelude::{
    AlignX, AlignY, ButtonDesc, ButtonVariant, Dim, RawNodeDesc, Rect, TextCtx, ThemeKind,
    TitleBarSlots, Vec2, ViewBuilder,
};
use unbound_i18n::Locale;
use unbound_settings::SettingsViewBuilderExt;
use unbound_text::GlyphQuad;
use unbound_ui::prelude::ThemePreference;
use unbound_widgets::{
    TITLE_BAR_HEIGHT, TitleBarDesc, UpdateBannerAction, UpdateBannerDesc, UpdateBannerLabels,
    UpdateBannerPartStates, UpdateBannerState, UpdateStatusBadgeDesc, UpdateStatusBadgeState,
    emit_update_banner_with_shaper, emit_update_status_badge,
};

use crate::i18n::SandboxStrings;

pub const NODE_TITLE_BAR: u64 = 50_000;
pub const BTN_TITLE_BAR_BACK: u64 = 50_010;
pub const BTN_TITLE_BAR_UPDATE_BADGE: u64 = 50_020;
pub const BTN_TITLE_BAR_THEME: u64 = 50_021;
pub const BTN_TITLE_BAR_LOCALE: u64 = 50_022;
pub const BTN_TITLE_BAR_SETTINGS: u64 = 50_023;
pub const NODE_GLOBAL_UPDATE_BANNER: u64 = 50_100;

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

pub fn emit_showcase_title_bar(view: &mut ViewBuilder<'_>, params: TitleBarRenderParams) {
    let strings = SandboxStrings::for_locale(params.locale);
    let mut desc = TitleBarDesc::new(strings.app_title);
    desc.id = NODE_TITLE_BAR;
    desc.height = TITLE_BAR_HEIGHT;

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
    let locale_label = locale_short_label(params.locale);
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
                    emit_update_status_badge(
                        BTN_TITLE_BAR_UPDATE_BADGE,
                        &badge_desc,
                        emit_ctx.state,
                        &[],
                    )
                },
            );
        }

        actions.theme_mode_toggle(BTN_TITLE_BAR_THEME, theme_pref, resolved_theme, false);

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
        .height(Dim::px(40.0));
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
}
