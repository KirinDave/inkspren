//! In-memory edit history & undo system for the TUI harness.
//!
//! A LIFO stack of [`EditRecord`]s, one per successful `edit_file` / `write_file` tool
//! execution, plus readable diff formatting and atomic undo restore. Zero new dependencies.

use std::path::{Path, PathBuf};

/// One recorded `edit_file` / `write_file` mutation.
#[derive(Clone, Debug)]
pub struct EditRecord {
    pub canonical_path: PathBuf,
    pub relative_path: String,
    pub tool: String,
    /// Previous contents (`None` = file did not exist before this edit).
    pub previous: Option<String>,
    /// New contents after the edit.
    pub new: String,
}

/// Read the current on-disk contents of `path`, or `None` if it does not exist.
pub fn read_previous_contents(path: &Path) -> Option<String> {
    std::fs::read_to_string(path).ok()
}

/// Atomically write `content` to `path` (tmp file in same dir + rename).
pub fn atomic_write_text(path: &Path, content: &str) -> Result<(), String> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("file");
    let tmp = parent.join(format!(".{fname}.undo.tmp.{}", std::process::id()));
    std::fs::write(&tmp, content).map_err(|e| format!("write tmp {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), path.display())
    })
}

/// Render a readable diff for `rec`: `-` removed lines / `+` added lines with 1-based line
/// numbers and a small context window. New files (previous == None) show everything as added.
pub fn format_diff(rec: &EditRecord) -> String {
    let mut out = format!("DIFF · {} · {}\n", rec.relative_path, rec.tool);
    const MAX_LINES: usize = 200;
    match &rec.previous {
        None => {
            out.push_str("(new file — all lines added)\n");
            for (i, line) in rec.new.lines().enumerate() {
                if i >= MAX_LINES {
                    out.push_str("... (diff truncated)\n");
                    break;
                }
                out.push_str(&format!("+ {:>5} | {line}\n", i + 1));
            }
        }
        Some(prev) => {
            let p: Vec<&str> = prev.lines().collect();
            let n: Vec<&str> = rec.new.lines().collect();
            let mut pre = 0usize;
            while pre < p.len() && pre < n.len() && p[pre] == n[pre] {
                pre += 1;
            }
            let mut suf = 0usize;
            while suf < p.len() - pre && suf < n.len() - pre && p[p.len() - 1 - suf] == n[n.len() - 1 - suf] {
                suf += 1;
            }
            let mut emitted = 0usize;
            let emit = |out: &mut String, marker: &str, num: usize, line: &str, emitted: &mut usize| {
                if *emitted >= MAX_LINES {
                    return;
                }
                out.push_str(&format!("{marker} {:>5} | {line}\n", num));
                *emitted += 1;
            };
            for i in pre.saturating_sub(2)..pre {
                emit(&mut out, " ", i + 1, p[i], &mut emitted);
            }
            for i in pre..p.len() - suf {
                emit(&mut out, "-", i + 1, p[i], &mut emitted);
            }
            for i in pre..n.len() - suf {
                emit(&mut out, "+", i + 1, n[i], &mut emitted);
            }
            for i in (n.len() - suf)..(n.len() - suf + 2).min(n.len()) {
                emit(&mut out, " ", i + 1, n[i], &mut emitted);
            }
            if p == n {
                out.push_str("(no changes)\n");
            }
        }
    }
    out
}

/// Undo one recorded edit: restore previous contents atomically (or delete the newly created
/// file if previous contents was `None`). Returns a human-readable description of the undo.
pub fn undo_record(rec: &EditRecord) -> Result<String, String> {
    match &rec.previous {
        Some(prev) => {
            atomic_write_text(&rec.canonical_path, prev)?;
            Ok(format!(
                "restored {} ({} bytes) from {}",
                rec.relative_path,
                prev.len(),
                rec.tool
            ))
        }
        None => {
            if rec.canonical_path.exists() {
                std::fs::remove_file(&rec.canonical_path)
                    .map_err(|e| format!("remove {}: {e}", rec.canonical_path.display()))?;
            }
            Ok(format!(
                "removed newly created {} (from {})",
                rec.relative_path, rec.tool
            ))
        }
    }
}

/// Undo `rec` and sync the shadow index: mark modified (restore) or deleted (new-file undo).
pub fn undo_and_notify_shadow(
    rec: &EditRecord,
    store: &mut crate::harness::shadow::ShadowStore,
) -> Result<String, String> {
    let msg = undo_record(rec)?;
    if let Ok(rel) = rec.canonical_path.strip_prefix(store.workdir()) {
        let rel = rel.to_string_lossy().replace('\\', "/");
        if rec.previous.is_some() {
            let _ = store.mark_modified_and_prioritize(&rel);
        } else {
            let _ = store.mark_deleted(&rel);
        }
    }
    Ok(msg)
}
