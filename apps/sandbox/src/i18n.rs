//! `unbound-3d-sandbox` 内置 7 语种（`en-US` / `zh-CN` / `zh-TW` / `ja-JP` / `ko-KR` / `de-DE` / `fr-FR`）本地化文案表。
//!
//! 词条单一真相源位于 `apps/sandbox/locales/*.toml`，由 `build.rs` 调用
//! `unbound-i18n-codegen` 在编译期校验 7 语种完整性与占位符对齐，并生成至 `OUT_DIR`。

include!(concat!(env!("OUT_DIR"), "/i18n_generated.rs"));

#[cfg(test)]
mod tests {
    use super::SandboxStrings;
    use unbound_i18n::Locale;

    #[test]
    fn all_seven_locales_static_strings_are_populated_and_isolated() {
        let non_en_locales = [Locale::JaJp, Locale::KoKr, Locale::DeDe, Locale::FrFr];

        type CatalogField = (&'static str, fn(&SandboxStrings) -> &str);
        let catalog_fields: [CatalogField; 28] = [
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
            ("btn_vertex_anim", |s| s.btn_vertex_anim),
            ("btn_turntable", |s| s.btn_turntable),
            ("updater_btn_check_updates", |s| s.updater_btn_check_updates),
            ("updater_btn_cancel", |s| s.updater_btn_cancel),
            ("updater_btn_open_releases", |s| s.updater_btn_open_releases),
            ("updater_btn_resume", |s| s.updater_btn_resume),
            ("updater_btn_pause", |s| s.updater_btn_pause),
            ("updater_btn_restart_and_update", |s| {
                s.updater_btn_restart_and_update
            }),
            ("updater_btn_resume_update", |s| s.updater_btn_resume_update),
            ("updater_btn_retry_check", |s| s.updater_btn_retry_check),
            ("updater_btn_releases", |s| s.updater_btn_releases),
            ("updater_btn_recheck", |s| s.updater_btn_recheck),
        ];

        let en = SandboxStrings::for_locale(Locale::EnUs);
        let zh_cn = SandboxStrings::for_locale(Locale::ZhCn);
        let zh_tw = SandboxStrings::for_locale(Locale::ZhTw);

        for (key, getter) in catalog_fields {
            for locale in Locale::ALL {
                let s = SandboxStrings::for_locale(locale);
                assert!(!getter(&s).is_empty(), "empty `{key}` for {locale:?}");
            }
            // 这些词条在简/繁中文中字形完全相同（如「工作室」「取消」「阴影」等）。
            let same_cjk = matches!(
                key,
                "app_title" | "btn_matcap_tex" | "quality_studio" | "updater_btn_cancel"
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
                            | "quality_studio"
                            | "quality_ultra"
                    ) | (
                        Locale::DeDe,
                        "btn_front_ccw" | "btn_front_cw" | "updater_btn_releases"
                    ) | (Locale::FrFr, "updater_btn_pause")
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

            if matches!(
                locale,
                Locale::JaJp | Locale::KoKr | Locale::DeDe | Locale::FrFr
            ) {
                assert_ne!(up_to_date, en.fmt_updater_status_up_to_date("0.1.0"));
                assert_ne!(dl_btn, en.fmt_updater_btn_download("v0.2.0"));
                assert_ne!(next_btn, en.fmt_btn_next_mode("Normals"));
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
    }
}
