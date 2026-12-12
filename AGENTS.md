<!-- PENGJ_TEMPLATE_START -->

# unbound-3d 编码规范
- **构建与测试**：统一走 `just check` / `just test`；定向测试一律用 `cargo nextest run`（禁用 `cargo test`，`--doc` 除外）。在**免编译环境**（非 CI 虚拟机且总内存 `<= 4 GiB` 或可用 `< 3 GiB`）下**严禁**本地运行 `cargo check`/`clippy`/`test`，仅本地跑秒级非编译门禁，若已提供高性能 PC Dagu 节点则默认全走 Dagu（Windows + 同机 WSL2 Linux）直替慢速云端 CI（仅硬分支保护要求 `ci/*` 时临合并前触发一次云端 CI），未提供 Dagu 时回落云端 CI（公开库走自身 CI，私有库走同组织 `ci-worker`，详见 `verify-routing` 与 `dagu` 技能）。
- **Rust 风格与静态检查**：编写地道 Rust，默认满足 `clippy::all`（`-D warnings` 零告警）并保持 `clippy::pedantic` 意识，遵循官方 Rust API Guidelines、Microsoft Pragmatic Rust Guidelines 与 Google Rust Style Guide（禁用 glob import、库代码避免 `unwrap`/`expect`、优先 `#[expect]` 替代 `#[allow]`）；与项目自身约定（含中文编程及本块外规则）冲突时以项目约定为准。
- **代码注释**：注释强制中文，专有名词保留英文。
- **代码语言守卫**：代码与字符串一律英文（中文仅限注释）；例外标 `lang-ok` / `lang-allow`，自检跑 `just gate-check`。
<!-- PENGJ_TEMPLATE_END -->


<!-- 项目专属规范写在下方（块外，模板更新时保留）。 -->

## Agent skills

### Issue tracker

Issue 存放在本仓库的 GitHub Issues（`unbound-ui/unbound-3d`），统一用 `gh` CLI 操作。详见 `docs/agents/issue-tracker.md`。

### Triage labels

使用默认五标签词汇表：`needs-triage` / `needs-info` / `ready-for-agent` / `ready-for-human` / `wontfix`。详见 `docs/agents/triage-labels.md`。

### Domain docs

single-context 布局：仓库根目录 `GLOSSARY.md` + `docs/adr/`。详见 `docs/agents/domain.md`。
