//! Slang 编译工具链、纯 SPIR-V 加载与反射导出的统一错误及诊断数据结构。

use std::fmt;
use std::path::PathBuf;

/// Slang 编译器诊断严重级别。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DiagnosticSeverity {
    /// 编译错误。
    Error,
    /// 编译警告。
    Warning,
    /// 补充提示信息。
    Note,
}

/// 单条结构化 Slang 源码诊断信息（保留精确文件路径、行号与列号）。
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ShaderDiagnostic {
    /// 触发诊断的源码路径（若编译器未输出则为 `None`）。
    pub file: Option<String>,
    /// 1-based 源码行号。
    pub line: Option<u32>,
    /// 1-based 源码列号。
    pub column: Option<u32>,
    /// 编译器错误码（如 `"E30015"`）。
    pub code: Option<String>,
    /// 诊断严重级别。
    pub severity: DiagnosticSeverity,
    /// 诊断摘要消息。
    pub message: String,
}

impl fmt::Display for ShaderDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let level = match self.severity {
            DiagnosticSeverity::Error => "error",
            DiagnosticSeverity::Warning => "warning",
            DiagnosticSeverity::Note => "note",
        };
        if let Some(file) = &self.file {
            write!(f, "{file}")?;
            if let Some(line) = self.line {
                write!(f, ":{line}")?;
                if let Some(col) = self.column {
                    write!(f, ":{col}")?;
                }
            }
            write!(f, ": ")?;
        }
        write!(f, "{level}")?;
        if let Some(code) = &self.code {
            write!(f, "[{code}]")?;
        }
        write!(f, ": {}", self.message)
    }
}

/// Slang 工具链、SPIR-V 运行时加载与热重载错误枚举。
#[derive(Debug)]
pub enum ShaderToolchainError {
    /// 找不到外部工具（如 `slangc` 或 `spirv-val`）。
    ToolNotFound {
        /// 工具名称。
        tool: String,
        /// 查找提示与失败说明。
        detail: String,
    },
    /// 编译或加载请求参数非法。
    InvalidRequest(String),
    /// 文件读写或进程启动发生 I/O 错误。
    Io {
        /// 出错时的操作上下文描述。
        context: String,
        /// 底层标准库 I/O 错误。
        source: std::io::Error,
    },
    /// `slangc` 编译失败，携带解析后的源码行号诊断与原始输出。
    CompileFailed {
        /// 编译失败的源文件路径。
        source_path: PathBuf,
        /// 结构化诊断列表（含文件、行号、列号与消息）。
        diagnostics: Vec<ShaderDiagnostic>,
        /// 编译器原始输出文本。
        raw_output: String,
    },
    /// `spirv-val` 字节码合法性校验失败。
    ValidationFailed {
        /// 校验失败的 SPIR-V 路径或标签。
        target: String,
        /// `spirv-val` 输出的错误信息。
        detail: String,
    },
    /// 运行时纯 SPIR-V 字节码格式或头部魔数非法。
    InvalidSpirv(String),
    /// 反射 JSON 解析或语义校验失败。
    ReflectionParse(String),
}

impl fmt::Display for ShaderToolchainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ToolNotFound { tool, detail } => {
                write!(f, "shader toolchain binary `{tool}` not found: {detail}")
            }
            Self::InvalidRequest(msg) => write!(f, "invalid shader toolchain request: {msg}"),
            Self::Io { context, source } => {
                write!(f, "shader toolchain I/O error ({context}): {source}")
            }
            Self::CompileFailed {
                source_path,
                diagnostics,
                raw_output,
            } => {
                write!(f, "slangc compilation failed for {}", source_path.display())?;
                if diagnostics.is_empty() {
                    if !raw_output.trim().is_empty() {
                        write!(f, ":\n{}", raw_output.trim())?;
                    }
                } else {
                    for diag in diagnostics {
                        write!(f, "\n  {diag}")?;
                    }
                }
                Ok(())
            }
            Self::ValidationFailed { target, detail } => {
                write!(f, "spirv-val validation failed for {target}: {detail}")
            }
            Self::InvalidSpirv(msg) => write!(f, "invalid SPIR-V binary: {msg}"),
            Self::ReflectionParse(msg) => {
                write!(f, "failed to parse shader reflection metadata: {msg}")
            }
        }
    }
}

impl std::error::Error for ShaderToolchainError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// 从 `slangc` 标准错误/输出中提取带源码路径与行号的结构化诊断信息。
///
/// 同时兼容两种官方输出格式：
/// 1. 现代多行格式：`error[E30015]: undefined identifier` 后紧跟 `--> path/to/file.slang:12:5`；
/// 2. 经典单行格式：`path/to/file.slang(12): error 30015: ...` 或 `path/to/file.slang:12:5: error: ...`。
#[must_use]
pub fn parse_slangc_diagnostics(raw_output: &str) -> Vec<ShaderDiagnostic> {
    let mut diagnostics = Vec::new();
    let lines: Vec<&str> = raw_output.lines().collect();
    let mut idx = 0usize;

    while idx < lines.len() {
        let trimmed = lines[idx].trim();

        // 格式 1：现代 `error[E30015]: message` + 下一行 `--> file:line:col`。
        if let Some((severity, code, message)) = parse_modern_header(trimmed) {
            let mut file = None;
            let mut line_num = None;
            let mut col_num = None;

            for lookahead in 1..=3 {
                let Some(next_line) = lines.get(idx + lookahead) else {
                    break;
                };
                let candidate = next_line.trim();
                if candidate.is_empty() {
                    continue;
                }
                if let Some((f, l, c)) = parse_arrow_location(candidate) {
                    file = Some(f);
                    line_num = Some(l);
                    col_num = c;
                    idx += lookahead;
                }
                break;
            }

            diagnostics.push(ShaderDiagnostic {
                file,
                line: line_num,
                column: col_num,
                code,
                severity,
                message,
            });
            idx += 1;
            continue;
        }

        // 格式 2：经典单行 `file(line): error ...` 或 `file:line:col: error: ...`。
        if let Some(diag) = parse_classic_line(trimmed) {
            diagnostics.push(diag);
        }

        idx += 1;
    }

    diagnostics
}

fn parse_modern_header(line: &str) -> Option<(DiagnosticSeverity, Option<String>, String)> {
    let (severity, rest) = if let Some(rest) = line.strip_prefix("error") {
        (DiagnosticSeverity::Error, rest)
    } else if let Some(rest) = line.strip_prefix("warning") {
        (DiagnosticSeverity::Warning, rest)
    } else {
        let rest = line.strip_prefix("note")?;
        (DiagnosticSeverity::Note, rest)
    };

    if let Some(after_bracket) = rest.strip_prefix('[') {
        let close = after_bracket.find("]:")?;
        let code = after_bracket[..close].trim();
        let message = after_bracket[close + 2..].trim();
        return Some((
            severity,
            (!code.is_empty()).then(|| code.to_owned()),
            message.to_owned(),
        ));
    }

    let message = rest.strip_prefix(':')?.trim();
    Some((severity, None, message.to_owned()))
}

fn parse_arrow_location(line: &str) -> Option<(String, u32, Option<u32>)> {
    let loc = line.strip_prefix("-->")?.trim();
    parse_colon_file_line_col(loc)
}

fn parse_colon_file_line_col(loc: &str) -> Option<(String, u32, Option<u32>)> {
    let (prefix, last) = loc.rsplit_once(':')?;
    let last_num = last.trim().parse::<u32>().ok()?;
    if let Some((file_part, mid)) = prefix.rsplit_once(':')
        && let Ok(line_num) = mid.trim().parse::<u32>()
    {
        return Some((file_part.trim().to_owned(), line_num, Some(last_num)));
    }
    Some((prefix.trim().to_owned(), last_num, None))
}

fn parse_classic_line(line: &str) -> Option<ShaderDiagnostic> {
    // 形式 A：`file.slang(42): error 30015: undefined identifier`
    if let Some((before_paren, after_paren)) = line.split_once("): ")
        && let Some((file, line_str)) = before_paren.rsplit_once('(')
        && let Ok(line_num) = line_str.trim().parse::<u32>()
    {
        let (severity, code, message) = parse_classic_tail(after_paren)?;
        return Some(ShaderDiagnostic {
            file: Some(file.trim().to_owned()),
            line: Some(line_num),
            column: None,
            code,
            severity,
            message,
        });
    }

    // 形式 B：`file.slang:42:7: error: ...` 或 `file.slang:42:7: error[E30015]: ...`
    for marker in [": error", ": warning", ": note"] {
        if let Some((loc_part, rest_with_marker)) = line.split_once(marker)
            && let Some((file, line_num, col_num)) = parse_colon_file_line_col(loc_part)
        {
            let synthetic = format!("{}{}", &marker[2..], rest_with_marker);
            if let Some((severity, code, message)) = parse_modern_header(&synthetic) {
                return Some(ShaderDiagnostic {
                    file: Some(file),
                    line: Some(line_num),
                    column: col_num,
                    code,
                    severity,
                    message,
                });
            }
        }
    }

    None
}

fn parse_classic_tail(tail: &str) -> Option<(DiagnosticSeverity, Option<String>, String)> {
    let trimmed = tail.trim();
    let (severity, rest) = if let Some(r) = trimmed.strip_prefix("error") {
        (DiagnosticSeverity::Error, r)
    } else if let Some(r) = trimmed.strip_prefix("warning") {
        (DiagnosticSeverity::Warning, r)
    } else {
        let r = trimmed.strip_prefix("note")?;
        (DiagnosticSeverity::Note, r)
    };

    let rest = rest.trim_start();
    if let Some((code_part, msg_part)) = rest.split_once(':') {
        let code = code_part.trim();
        let code_opt = (!code.is_empty()).then(|| code.to_owned());
        return Some((severity, code_opt, msg_part.trim().to_owned()));
    }
    Some((severity, None, rest.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::{DiagnosticSeverity, parse_slangc_diagnostics};

    #[test]
    fn parses_modern_and_classic_slangc_diagnostics_with_exact_line_numbers() {
        let modern = "\
error[E30015]: undefined identifier
 --> /tmp/custom_toon.slang:17:12
  |
17 |     return missing_var;
  |            ^^^^^^^^^^^ undefined identifier 'missing_var'.
--'";
        let parsed = parse_slangc_diagnostics(modern);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].severity, DiagnosticSeverity::Error);
        assert_eq!(parsed[0].code.as_deref(), Some("E30015"));
        assert_eq!(parsed[0].file.as_deref(), Some("/tmp/custom_toon.slang"));
        assert_eq!(parsed[0].line, Some(17));
        assert_eq!(parsed[0].column, Some(12));
        assert_eq!(parsed[0].message, "undefined identifier");

        let classic = "C:\\shaders\\outline.slang(42): error 30015: undefined identifier 'foo'\n\
/src/post.slang:9:4: warning: unused variable 'bar'";
        let classic_parsed = parse_slangc_diagnostics(classic);
        assert_eq!(classic_parsed.len(), 2);
        assert_eq!(
            classic_parsed[0].file.as_deref(),
            Some("C:\\shaders\\outline.slang")
        );
        assert_eq!(classic_parsed[0].line, Some(42));
        assert_eq!(classic_parsed[0].code.as_deref(), Some("30015"));
        assert_eq!(classic_parsed[1].severity, DiagnosticSeverity::Warning);
        assert_eq!(classic_parsed[1].line, Some(9));
        assert_eq!(classic_parsed[1].column, Some(4));
    }
}
