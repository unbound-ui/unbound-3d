use std::fmt;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DiagnosticSeverity {
    Error,
    Warning,
    Note,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ShaderDiagnostic {
    pub file: Option<String>,
    pub line: Option<u32>,
    pub column: Option<u32>,
    pub code: Option<String>,
    pub severity: DiagnosticSeverity,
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

#[derive(Debug)]
pub enum ShaderToolchainError {
    ToolNotFound {
        tool: String,
        detail: String,
    },
    InvalidRequest(String),
    Io {
        context: String,
        source: std::io::Error,
    },
    CompileFailed {
        source_path: PathBuf,
        diagnostics: Vec<ShaderDiagnostic>,
        raw_output: String,
    },
    ValidationFailed {
        target: String,
        detail: String,
    },
    InvalidSpirv(String),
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

#[must_use]
pub fn parse_slangc_diagnostics(raw_output: &str) -> Vec<ShaderDiagnostic> {
    let mut diagnostics = Vec::new();
    let lines: Vec<&str> = raw_output.lines().collect();
    let mut idx = 0usize;

    while idx < lines.len() {
        let trimmed = lines[idx].trim();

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
