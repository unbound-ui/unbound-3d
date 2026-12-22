//! 编译期校验 7 语种 Sandbox 界面词典并生成 `OUT_DIR/i18n_generated.rs`。

use unbound_i18n_codegen::{CatalogConfig, DEFAULT_BUILTIN_LOCALES};

fn main() {
    CatalogConfig::new("SandboxStrings", "locales")
        .out_file("i18n_generated.rs")
        .base_locale("en-US")
        .required_locales(DEFAULT_BUILTIN_LOCALES)
        .generate();
}
