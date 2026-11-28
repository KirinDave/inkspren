//! Pure allowlisted shell read-slice parser and exact POSIX line-range byte resolver.
//!
//! Recognizes strictly read-only, unmodified shell read/slice commands (`cat`, `sed -n`, `head`,
//! `tail`, and `&&`-chained combinations with optional literal `echo` separators) so the harness
//! can stitch matching slices directly from `.shadow-ikv/*.ikv` cartridges instead of spawning a
//! shell and raw-prefilling thousands of tokens.
//!
//! Any command containing unsafe or non-slice shell syntax (`|`, `;`, `>`, `<`, `$(`, `` ` ``,
//! unquoted/double-quoted `$`, newlines, background `&`, `||`, globs `* ? [ ]`, unsupported flags,
//! or commands outside the strict allowlist) is immediately rejected (`None`) and falls through to
//! the normal sandboxed shell execution path.

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SliceSpec {
    WholeFile,
    LineRange { start: usize, end: Option<usize> }, // 1-based inclusive
    TailLines(usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShellSlicePart {
    FileSlice { path: String, spec: SliceSpec },
    LiteralText(String), // e.g., from `echo =====` -> "=====\n"
}

#[derive(Clone, Debug)]
struct ShellTok {
    text: String,
    /// True if any `$` appeared inside this token (only possible inside single quotes!).
    has_single_quoted_dollar: bool,
    /// True if any backslash appeared inside this token (only possible inside single quotes!).
    has_backslash: bool,
}

fn is_forbidden_unquoted(ch: char) -> bool {
    matches!(
        ch,
        '|' | ';'
            | '>'
            | '<'
            | '`'
            | '$'
            | '('
            | ')'
            | '{'
            | '}'
            | '*'
            | '?'
            | '['
            | ']'
            | '~'
            | '!'
            | '#'
            | '\\'
            | '\n'
            | '\r'
            | '\0'
    )
}

fn is_forbidden_in_quotes(ch: char) -> bool {
    matches!(ch, '*' | '?' | '[' | ']' | '`' | '\n' | '\r' | '\0')
}

/// Strictly tokenize `command` into `&&`-delimited command segments.
/// Returns `None` on any forbidden metacharacter, unclosed quote, or empty segment.
fn tokenize_and_chain(command: &str) -> Option<Vec<Vec<ShellTok>>> {
    if command.trim().is_empty() {
        return None;
    }
    if command.contains('\n') || command.contains('\r') || command.contains('\0') {
        return None;
    }

    let chars: Vec<char> = command.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut segments: Vec<Vec<ShellTok>> = Vec::new();
    let mut cur_seg: Vec<ShellTok> = Vec::new();

    while i < n {
        while i < n && (chars[i] == ' ' || chars[i] == '\t') {
            i += 1;
        }
        if i >= n {
            break;
        }

        // Handle `&&` separator (strictly reject single `&` or `&&&`)
        if chars[i] == '&' {
            if i + 1 < n && chars[i + 1] == '&' && (i + 2 >= n || chars[i + 2] != '&') {
                if cur_seg.is_empty() {
                    return None;
                }
                segments.push(std::mem::take(&mut cur_seg));
                i += 2;
                continue;
            } else {
                return None;
            }
        }

        if is_forbidden_unquoted(chars[i]) {
            return None;
        }

        let mut text = String::new();
        let mut has_sq_dollar = false;
        let mut has_bs = false;
        let mut saw_any = false;

        while i < n && chars[i] != ' ' && chars[i] != '\t' && chars[i] != '&' {
            match chars[i] {
                '\'' => {
                    saw_any = true;
                    i += 1;
                    let mut closed = false;
                    while i < n {
                        let c = chars[i];
                        i += 1;
                        if c == '\'' {
                            closed = true;
                            break;
                        }
                        if is_forbidden_in_quotes(c) {
                            return None;
                        }
                        if c == '$' {
                            // Reject `$(` even inside single quotes for defense-in-depth
                            if i < n && chars[i] == '(' {
                                return None;
                            }
                            has_sq_dollar = true;
                        }
                        if c == '\\' {
                            has_bs = true;
                        }
                        text.push(c);
                    }
                    if !closed {
                        return None;
                    }
                }
                '"' => {
                    saw_any = true;
                    i += 1;
                    let mut closed = false;
                    while i < n {
                        let c = chars[i];
                        i += 1;
                        if c == '"' {
                            closed = true;
                            break;
                        }
                        // Double quotes allow shell expansion for `$`, `` ` ``, `\`, `!` -> reject!
                        if is_forbidden_in_quotes(c) || matches!(c, '$' | '\\' | '!') {
                            return None;
                        }
                        text.push(c);
                    }
                    if !closed {
                        return None;
                    }
                }
                c => {
                    if is_forbidden_unquoted(c) {
                        return None;
                    }
                    saw_any = true;
                    text.push(c);
                    i += 1;
                }
            }
        }

        if saw_any {
            cur_seg.push(ShellTok {
                text,
                has_single_quoted_dollar: has_sq_dollar,
                has_backslash: has_bs,
            });
        }
    }

    if cur_seg.is_empty() {
        return None;
    }
    segments.push(cur_seg);
    Some(segments)
}

fn parse_pos_usize(s: &str) -> Option<usize> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let v = s.parse::<usize>().ok()?;
    if v == 0 {
        None
    } else {
        Some(v)
    }
}

fn parse_nonneg_usize(s: &str) -> Option<usize> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse::<usize>().ok()
}

fn is_valid_path_tok(tok: &ShellTok, allow_leading_dash: bool) -> bool {
    if tok.text.is_empty() || tok.text == "-" || tok.has_single_quoted_dollar || tok.text.contains('$') {
        return false;
    }
    if !allow_leading_dash && tok.text.starts_with('-') {
        return false;
    }
    true
}

fn parse_sed_expr(tok: &ShellTok) -> Option<SliceSpec> {
    let s = tok.text.as_str();
    if s.len() < 2 || !s.ends_with('p') {
        return None;
    }
    let body = &s[..s.len() - 1];
    if let Some((a_str, b_str)) = body.split_once(',') {
        let start = parse_pos_usize(a_str)?;
        if b_str == "$" {
            // `$` must have come from single quotes (tokenizer already forbids unquoted/double-quoted `$`)
            if !tok.has_single_quoted_dollar {
                return None;
            }
            Some(SliceSpec::LineRange { start, end: None })
        } else {
            let end = parse_pos_usize(b_str)?;
            if end < start {
                return None;
            }
            Some(SliceSpec::LineRange {
                start,
                end: Some(end),
            })
        }
    } else {
        let line = parse_pos_usize(body)?;
        Some(SliceSpec::LineRange {
            start: line,
            end: Some(line),
        })
    }
}

fn parse_segment(toks: &[ShellTok]) -> Option<ShellSlicePart> {
    let cmd = toks.first()?;
    if cmd.has_single_quoted_dollar {
        return None;
    }
    match cmd.text.as_str() {
        "cat" => match toks.len() {
            2 => {
                if !is_valid_path_tok(&toks[1], false) {
                    return None;
                }
                Some(ShellSlicePart::FileSlice {
                    path: toks[1].text.clone(),
                    spec: SliceSpec::WholeFile,
                })
            }
            3 if toks[1].text == "--" => {
                if !is_valid_path_tok(&toks[2], true) {
                    return None;
                }
                Some(ShellSlicePart::FileSlice {
                    path: toks[2].text.clone(),
                    spec: SliceSpec::WholeFile,
                })
            }
            _ => None,
        },
        "sed" => {
            // Allow:
            //   sed -n <expr> [--] <single_path>
            //   sed -n -e <expr> [--] <single_path>
            if toks.len() < 4 || toks[1].text != "-n" {
                return None;
            }
            let (expr_tok, rest) = if toks[2].text == "-e" {
                if toks.len() < 5 {
                    return None;
                }
                (&toks[3], &toks[4..])
            } else {
                (&toks[2], &toks[3..])
            };
            let spec = parse_sed_expr(expr_tok)?;
            let path = match rest {
                [p] if is_valid_path_tok(p, false) => p.text.clone(),
                [dd, p] if dd.text == "--" && is_valid_path_tok(p, true) => p.text.clone(),
                _ => return None,
            };
            Some(ShellSlicePart::FileSlice { path, spec })
        }
        "head" => match toks.len() {
            2 => {
                if !is_valid_path_tok(&toks[1], false) {
                    return None;
                }
                Some(ShellSlicePart::FileSlice {
                    path: toks[1].text.clone(),
                    spec: SliceSpec::LineRange {
                        start: 1,
                        end: Some(10),
                    },
                })
            }
            3 => {
                let flag = toks[1].text.as_str();
                if !is_valid_path_tok(&toks[2], false) {
                    return None;
                }
                let n = if let Some(rest) = flag.strip_prefix("-n") {
                    parse_pos_usize(rest)?
                } else if let Some(rest) = flag.strip_prefix('-') {
                    parse_pos_usize(rest)?
                } else {
                    return None;
                };
                Some(ShellSlicePart::FileSlice {
                    path: toks[2].text.clone(),
                    spec: SliceSpec::LineRange {
                        start: 1,
                        end: Some(n),
                    },
                })
            }
            4 if toks[1].text == "-n" => {
                if toks[2].has_single_quoted_dollar || !is_valid_path_tok(&toks[3], false) {
                    return None;
                }
                let n = parse_pos_usize(&toks[2].text)?;
                Some(ShellSlicePart::FileSlice {
                    path: toks[3].text.clone(),
                    spec: SliceSpec::LineRange {
                        start: 1,
                        end: Some(n),
                    },
                })
            }
            _ => None,
        },
        "tail" => match toks.len() {
            2 => {
                if !is_valid_path_tok(&toks[1], false) {
                    return None;
                }
                Some(ShellSlicePart::FileSlice {
                    path: toks[1].text.clone(),
                    spec: SliceSpec::TailLines(10),
                })
            }
            3 => {
                let flag = toks[1].text.as_str();
                if !is_valid_path_tok(&toks[2], false) {
                    return None;
                }
                let spec = if let Some(rest) = flag.strip_prefix("-n") {
                    if let Some(plus) = rest.strip_prefix('+') {
                        let start = parse_nonneg_usize(plus)?.max(1);
                        SliceSpec::LineRange { start, end: None }
                    } else {
                        SliceSpec::TailLines(parse_pos_usize(rest)?)
                    }
                } else if let Some(rest) = flag.strip_prefix('-') {
                    SliceSpec::TailLines(parse_pos_usize(rest)?)
                } else if let Some(plus) = flag.strip_prefix('+') {
                    let start = parse_nonneg_usize(plus)?.max(1);
                    SliceSpec::LineRange { start, end: None }
                } else {
                    return None;
                };
                Some(ShellSlicePart::FileSlice {
                    path: toks[2].text.clone(),
                    spec,
                })
            }
            4 if toks[1].text == "-n" => {
                if toks[2].has_single_quoted_dollar || !is_valid_path_tok(&toks[3], false) {
                    return None;
                }
                let arg = toks[2].text.as_str();
                let spec = if let Some(plus) = arg.strip_prefix('+') {
                    let start = parse_nonneg_usize(plus)?.max(1);
                    SliceSpec::LineRange { start, end: None }
                } else {
                    SliceSpec::TailLines(parse_pos_usize(arg)?)
                };
                Some(ShellSlicePart::FileSlice {
                    path: toks[3].text.clone(),
                    spec,
                })
            }
            _ => None,
        },
        "echo" => {
            let args = &toks[1..];
            if let Some(first) = args.first() {
                if first.text.starts_with('-') {
                    return None;
                }
            }
            let mut out = String::new();
            for (idx, a) in args.iter().enumerate() {
                // Reject `$` or `\` in echo arguments (shell echo implementations differ on `\n`/`\c`)
                if a.has_single_quoted_dollar || a.has_backslash || a.text.contains('$') {
                    return None;
                }
                if idx > 0 {
                    out.push(' ');
                }
                out.push_str(&a.text);
            }
            out.push('\n');
            Some(ShellSlicePart::LiteralText(out))
        }
        _ => None,
    }
}

/// Strictly parse a pure read-only shell read/slice command (or `&&`-chain with optional `echo`
/// separators) into ordered `ShellSlicePart`s. Returns `None` if ANY segment is outside the
/// allowlist, contains unsafe shell syntax, or produces zero `FileSlice` parts.
pub fn parse_shell_read_slices(command: &str) -> Option<Vec<ShellSlicePart>> {
    let segs = tokenize_and_chain(command)?;
    let mut parts = Vec::with_capacity(segs.len());
    let mut has_file_slice = false;

    for seg in &segs {
        let part = parse_segment(seg)?;
        if matches!(part, ShellSlicePart::FileSlice { .. }) {
            has_file_slice = true;
        }
        parts.push(part);
    }

    if !has_file_slice {
        return None;
    }
    Some(parts)
}

/// Resolve a `SliceSpec` against raw `file_text` to exact 1-based inclusive line numbers and
/// half-open UTF-8 byte offsets: `(start_line_1based, end_line_1based, byte_start, byte_end)`.
///
/// Matches POSIX `cat` / `head` / `tail` / `sed -n` line selection semantics (preserving each
/// selected line's trailing `'\n'` if present in `file_text`). Returns `None` if the file or
/// resolved line range is empty.
pub fn resolve_line_range(
    file_text: &str,
    spec: &SliceSpec,
) -> Option<(usize, usize, usize, usize)> {
    if file_text.is_empty() {
        return None;
    }

    // Build exact (byte_start, byte_end_including_newline) spans for every line.
    let bytes = file_text.as_bytes();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut line_start = 0usize;
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            spans.push((line_start, idx + 1));
            line_start = idx + 1;
        }
    }
    if line_start < bytes.len() {
        spans.push((line_start, bytes.len()));
    }

    let total = spans.len();
    if total == 0 {
        return None;
    }

    let (s, e) = match *spec {
        SliceSpec::WholeFile => (1usize, total),
        SliceSpec::LineRange { start, end } => {
            let s = start.max(1);
            if s > total {
                return None;
            }
            let e = match end {
                Some(ev) => ev.min(total),
                None => total,
            };
            if s > e {
                return None;
            }
            (s, e)
        }
        SliceSpec::TailLines(n) => {
            if n == 0 {
                return None;
            }
            let s = total.saturating_sub(n) + 1;
            (s, total)
        }
    };

    let b_start = spans[s - 1].0;
    let b_end = spans[e - 1].1;
    Some((s, e, b_start, b_end))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shell_slice_parser_allowlist_and_rejections() {
        // 1. Valid single commands
        assert_eq!(
            parse_shell_read_slices("cat src/ikv.rs"),
            Some(vec![ShellSlicePart::FileSlice {
                path: "src/ikv.rs".into(),
                spec: SliceSpec::WholeFile,
            }])
        );
        assert_eq!(
            parse_shell_read_slices("cat -- src/ikv.rs"),
            Some(vec![ShellSlicePart::FileSlice {
                path: "src/ikv.rs".into(),
                spec: SliceSpec::WholeFile,
            }])
        );
        assert_eq!(
            parse_shell_read_slices("sed -n '1,120p' src/harness/shadow.rs"),
            Some(vec![ShellSlicePart::FileSlice {
                path: "src/harness/shadow.rs".into(),
                spec: SliceSpec::LineRange {
                    start: 1,
                    end: Some(120),
                },
            }])
        );
        assert_eq!(
            parse_shell_read_slices(r#"sed -n "560,1000p" src/harness/tui.rs"#),
            Some(vec![ShellSlicePart::FileSlice {
                path: "src/harness/tui.rs".into(),
                spec: SliceSpec::LineRange {
                    start: 560,
                    end: Some(1000),
                },
            }])
        );
        assert_eq!(
            parse_shell_read_slices("sed -n -e '560,1000p' src/harness/tui.rs"),
            Some(vec![ShellSlicePart::FileSlice {
                path: "src/harness/tui.rs".into(),
                spec: SliceSpec::LineRange {
                    start: 560,
                    end: Some(1000),
                },
            }])
        );
        assert_eq!(
            parse_shell_read_slices("sed -n '42p' src/ikv.rs"),
            Some(vec![ShellSlicePart::FileSlice {
                path: "src/ikv.rs".into(),
                spec: SliceSpec::LineRange {
                    start: 42,
                    end: Some(42),
                },
            }])
        );
        assert_eq!(
            parse_shell_read_slices("sed -n '100,$p' src/ikv.rs"),
            Some(vec![ShellSlicePart::FileSlice {
                path: "src/ikv.rs".into(),
                spec: SliceSpec::LineRange {
                    start: 100,
                    end: None,
                },
            }])
        );
        assert_eq!(
            parse_shell_read_slices("head src/ikv.rs"),
            Some(vec![ShellSlicePart::FileSlice {
                path: "src/ikv.rs".into(),
                spec: SliceSpec::LineRange {
                    start: 1,
                    end: Some(10),
                },
            }])
        );
        assert_eq!(
            parse_shell_read_slices("head -n 200 src/ikv.rs"),
            Some(vec![ShellSlicePart::FileSlice {
                path: "src/ikv.rs".into(),
                spec: SliceSpec::LineRange {
                    start: 1,
                    end: Some(200),
                },
            }])
        );
        assert_eq!(
            parse_shell_read_slices("head -n200 src/ikv.rs"),
            Some(vec![ShellSlicePart::FileSlice {
                path: "src/ikv.rs".into(),
                spec: SliceSpec::LineRange {
                    start: 1,
                    end: Some(200),
                },
            }])
        );
        assert_eq!(
            parse_shell_read_slices("head -50 src/ikv.rs"),
            Some(vec![ShellSlicePart::FileSlice {
                path: "src/ikv.rs".into(),
                spec: SliceSpec::LineRange {
                    start: 1,
                    end: Some(50),
                },
            }])
        );
        assert_eq!(
            parse_shell_read_slices("tail src/ikv.rs"),
            Some(vec![ShellSlicePart::FileSlice {
                path: "src/ikv.rs".into(),
                spec: SliceSpec::TailLines(10),
            }])
        );
        assert_eq!(
            parse_shell_read_slices("tail -n 300 src/ikv.rs"),
            Some(vec![ShellSlicePart::FileSlice {
                path: "src/ikv.rs".into(),
                spec: SliceSpec::TailLines(300),
            }])
        );
        assert_eq!(
            parse_shell_read_slices("tail -n300 src/ikv.rs"),
            Some(vec![ShellSlicePart::FileSlice {
                path: "src/ikv.rs".into(),
                spec: SliceSpec::TailLines(300),
            }])
        );
        assert_eq!(
            parse_shell_read_slices("tail -300 src/ikv.rs"),
            Some(vec![ShellSlicePart::FileSlice {
                path: "src/ikv.rs".into(),
                spec: SliceSpec::TailLines(300),
            }])
        );
        assert_eq!(
            parse_shell_read_slices("tail -n +50 src/ikv.rs"),
            Some(vec![ShellSlicePart::FileSlice {
                path: "src/ikv.rs".into(),
                spec: SliceSpec::LineRange {
                    start: 50,
                    end: None,
                },
            }])
        );
        assert_eq!(
            parse_shell_read_slices("tail +50 src/ikv.rs"),
            Some(vec![ShellSlicePart::FileSlice {
                path: "src/ikv.rs".into(),
                spec: SliceSpec::LineRange {
                    start: 50,
                    end: None,
                },
            }])
        );
        assert_eq!(
            parse_shell_read_slices("tail -n +0 src/ikv.rs"),
            Some(vec![ShellSlicePart::FileSlice {
                path: "src/ikv.rs".into(),
                spec: SliceSpec::LineRange {
                    start: 1,
                    end: None,
                },
            }])
        );

        // 2. Valid &&-chained command with echo separator
        assert_eq!(
            parse_shell_read_slices(
                "sed -n '820,900p' src/harness/tools.rs && echo ===== && sed -n '1,120p' src/harness/shadow.rs"
            ),
            Some(vec![
                ShellSlicePart::FileSlice {
                    path: "src/harness/tools.rs".into(),
                    spec: SliceSpec::LineRange {
                        start: 820,
                        end: Some(900),
                    },
                },
                ShellSlicePart::LiteralText("=====\n".into()),
                ShellSlicePart::FileSlice {
                    path: "src/harness/shadow.rs".into(),
                    spec: SliceSpec::LineRange {
                        start: 1,
                        end: Some(120),
                    },
                },
            ])
        );
        assert_eq!(
            parse_shell_read_slices(
                r#"head -n 80 src/a.rs && echo "=== NEXT FILE ===" && tail -n 120 src/b.rs"#
            ),
            Some(vec![
                ShellSlicePart::FileSlice {
                    path: "src/a.rs".into(),
                    spec: SliceSpec::LineRange {
                        start: 1,
                        end: Some(80),
                    },
                },
                ShellSlicePart::LiteralText("=== NEXT FILE ===\n".into()),
                ShellSlicePart::FileSlice {
                    path: "src/b.rs".into(),
                    spec: SliceSpec::TailLines(120),
                },
            ])
        );

        // 3. Strict rejections (MUST all return None!)
        let rejected = [
            "",
            "   ",
            "echo hi",
            "echo ===== && echo -----",
            "sed -i '1,10p' src/ikv.rs",
            "sed -i '' 's/a/b/' src/ikv.rs",
            "sed 's/a/b/' src/ikv.rs",
            "sed -n '1,10p;20,30p' src/ikv.rs",
            "sed -n -e '1,10p' -e '20,30p' src/ikv.rs",
            "sed -n '0,10p' src/ikv.rs",
            "sed -n '20,10p' src/ikv.rs",
            r#"sed -n "100,$p" src/ikv.rs"#,
            "sed -n 100,$p src/ikv.rs",
            "nl -ba src/ikv.rs | sed -n '1,10p'",
            "grep -n fn src/ikv.rs",
            "cat a.rs > b.rs",
            "cat < a.rs",
            "cat $(foo)",
            "cat `foo`",
            "cat $FILE",
            "cat *.rs",
            "cat src/?.rs",
            "cat src/[ab].rs",
            "cat a.rs; cat b.rs",
            "cat a.rs &",
            "cat a.rs || cat b.rs",
            "cat a.rs b.rs",
            "head -c 100 src/ikv.rs",
            "head -n -10 src/ikv.rs",
            "head -n 0 src/ikv.rs",
            "tail -n 0 src/ikv.rs",
            "tail -f src/ikv.rs",
            "echo -n ===== && cat src/ikv.rs",
            "echo -e 'a\\nb' && cat src/ikv.rs",
            "python3 -c 'print(open(\"src/ikv.rs\").read())'",
            "cat src/ikv.rs &&",
            "&& cat src/ikv.rs",
            "cat 'unclosed",
            "cat src/a.rs\ncat src/b.rs",
        ];
        for cmd in rejected {
            assert_eq!(
                parse_shell_read_slices(cmd),
                None,
                "command MUST be rejected: {cmd:?}"
            );
        }
    }

    #[test]
    fn test_resolve_line_range_exact_posix_semantics() {
        // Empty file -> None
        assert_eq!(resolve_line_range("", &SliceSpec::WholeFile), None);
        assert_eq!(resolve_line_range("", &SliceSpec::TailLines(5)), None);

        // File WITH trailing newline (5 lines)
        let text_nl = "line1\nline2\nline3\nline4\nline5\n";
        let (s, e, b0, b1) = resolve_line_range(text_nl, &SliceSpec::WholeFile).unwrap();
        assert_eq!((s, e), (1, 5));
        assert_eq!(&text_nl[b0..b1], text_nl);

        let (s, e, b0, b1) = resolve_line_range(
            text_nl,
            &SliceSpec::LineRange {
                start: 2,
                end: Some(4),
            },
        )
        .unwrap();
        assert_eq!((s, e), (2, 4));
        assert_eq!(&text_nl[b0..b1], "line2\nline3\nline4\n");

        let (s, e, b0, b1) = resolve_line_range(
            text_nl,
            &SliceSpec::LineRange {
                start: 3,
                end: Some(3),
            },
        )
        .unwrap();
        assert_eq!((s, e), (3, 3));
        assert_eq!(&text_nl[b0..b1], "line3\n");

        let (s, e, b0, b1) = resolve_line_range(
            text_nl,
            &SliceSpec::LineRange {
                start: 4,
                end: None,
            },
        )
        .unwrap();
        assert_eq!((s, e), (4, 5));
        assert_eq!(&text_nl[b0..b1], "line4\nline5\n");

        // End out of bounds clamps cleanly to EOF
        let (s, e, b0, b1) = resolve_line_range(
            text_nl,
            &SliceSpec::LineRange {
                start: 4,
                end: Some(999),
            },
        )
        .unwrap();
        assert_eq!((s, e), (4, 5));
        assert_eq!(&text_nl[b0..b1], "line4\nline5\n");

        // Start past EOF -> None
        assert_eq!(
            resolve_line_range(
                text_nl,
                &SliceSpec::LineRange {
                    start: 6,
                    end: Some(10),
                },
            ),
            None
        );

        // TailLines exact semantics
        let (s, e, b0, b1) = resolve_line_range(text_nl, &SliceSpec::TailLines(2)).unwrap();
        assert_eq!((s, e), (4, 5));
        assert_eq!(&text_nl[b0..b1], "line4\nline5\n");

        let (s, e, b0, b1) = resolve_line_range(text_nl, &SliceSpec::TailLines(100)).unwrap();
        assert_eq!((s, e), (1, 5));
        assert_eq!(&text_nl[b0..b1], text_nl);

        assert_eq!(resolve_line_range(text_nl, &SliceSpec::TailLines(0)), None);

        // File WITHOUT trailing newline (3 lines)
        let text_no_nl = "alpha\nbeta\ngamma";
        let (s, e, b0, b1) = resolve_line_range(text_no_nl, &SliceSpec::WholeFile).unwrap();
        assert_eq!((s, e), (1, 3));
        assert_eq!(&text_no_nl[b0..b1], text_no_nl);

        let (s, e, b0, b1) = resolve_line_range(text_no_nl, &SliceSpec::TailLines(2)).unwrap();
        assert_eq!((s, e), (2, 3));
        assert_eq!(&text_no_nl[b0..b1], "beta\ngamma");

        let (s, e, b0, b1) = resolve_line_range(
            text_no_nl,
            &SliceSpec::LineRange {
                start: 3,
                end: Some(3),
            },
        )
        .unwrap();
        assert_eq!((s, e), (3, 3));
        assert_eq!(&text_no_nl[b0..b1], "gamma");
    }
}
