//! In-memory edit history & undo stack for the TUI harness.
//!
//! Records a snapshot (canonical path, relative display path, tool name, previous contents as
//! `Option<String>` — `None` means the file did not previously exist — and new contents) before
//! every successful `edit_file` / `write_file` execution. `/diff` shows the most recent snapshot
//! as a readable line diff; `/undo` pops the most recent entry and restores the previous contents
//! atomically (or removes the newly created file when there was no previous contents).

use crate::harness::shadow::ShadowStore;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct EditSnapshot {
    pub canonical_path: PathBuf,
    pub rel_path: String,
    pub tool: String,
    pub previous: Option<String>,
    pub new: String,
}

#[derive(Clone, Debug, Default)]
pub struct EditHistory {
    stack: Vec<EditSnapshot>,
}

impl EditHistory {
    pub fn new() -> Self {
        Self { stack: Vec::new() }
    }

    pub fn push(&mut self, snap: EditSnapshot) {
        self.stack.push(snap);
    }

    pub fn pop(&mut self) -> Option<EditSnapshot> {
        self.stack.pop()
    }

    pub fn peek(&self) -> Option<&EditSnapshot> {
        self.stack.last()
    }

    pub fn len(&self) -> usize {
        self.stack.len()
    }

    pub fn is_empty(&self) -> bool {
        self.stack.is_empty()
    }

    pub fn clear(&mut self) {
        self.stack.clear();
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum DiffTag {
    Removed,
    Added,
}

#[derive(Clone, Debug)]
struct DiffLine {
    tag: DiffTag,
    old_no: Option<usize>,
    new_no: Option<usize>,
    text: String,
}

fn compute_diff(old: &[&str], new: &[&str]) -> Vec<DiffLine> {
    // LCS-based line diff; fall back to a naive replace-everything when the line-pair product is
    // too large to build the DP table safely.
    if old.len() * new.len() > 3_000_000 {
        let mut out = Vec::new();
        for (i, l) in old.iter().enumerate() {
            out.push(DiffLine { tag: DiffTag::Removed, old_no: Some(i + 1), new_no: None, text: l.to_string() });
        }
        for (i, l) in new.iter().enumerate() {
            out.push(DiffLine { tag: DiffTag::Added, old_no: None, new_no: Some(i + 1), text: l.to_string() });
        }
        return out;
    }

    let n = old.len();
    let m = new.len();
    let mut dp = vec![vec![0usize; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i][j] = if old[i] == new[j] {
                dp[i + 1][j + 1] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }

    let mut out = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < n && j < m {
        if old[i] == new[j] {
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            out.push(DiffLine { tag: DiffTag::Removed, old_no: Some(i + 1), new_no: None, text: old[i].to_string() });
            i += 1;
        } else {
            out.push(DiffLine { tag: DiffTag::Added, old_no: None, new_no: Some(j + 1), text: new[j].to_string() });
            j += 1;
        }
    }
    while i < n {
        out.push(DiffLine { tag: DiffTag::Removed, old_no: Some(i + 1), new_no: None, text: old[i].to_string() });
        i += 1;
    }
    while j < m {
        out.push(DiffLine { tag: DiffTag::Added, old_no: None, new_no: Some(j + 1), text: new[j].to_string() });
        j += 1;
    }
    out
}

/// Render a clean, readable line diff for the snapshot.
pub fn format_diff(snap: &EditSnapshot) -> String {
    let mut out = String::new();
    match &snap.previous {
        None => {
            out.push_str(&format!(
                "diff {} ({}) — new file\n",
                snap.rel_path, snap.tool
            ));
            for (i, line) in snap.new.lines().enumerate() {
                out.push_str(&format!("+{:>5} | {line}\n", i + 1));
            }
            if snap.new.is_empty() {
                out.push_str("(empty file)\n");
            }
        }
        Some(prev) => {
            out.push_str(&format!("diff {} ({})\n", snap.rel_path, snap.tool));
            out.push_str(&format!("--- a/{}\n+++ b/{}\n", snap.rel_path, snap.rel_path));
            let old_lines: Vec<&str> = prev.lines().collect();
            let new_lines: Vec<&str> = snap.new.lines().collect();
            let diff = compute_diff(&old_lines, &new_lines);
            if diff.is_empty() {
                out.push_str("(no line changes)\n");
            } else {
                for dl in diff {
                    match dl.tag {
                        DiffTag::Removed => {
                            out.push_str(&format!("-{:>5} | {}\n", dl.old_no.unwrap_or(0), dl.text));
                        }
                        DiffTag::Added => {
                            out.push_str(&format!("+{:>5} | {}\n", dl.new_no.unwrap_or(0), dl.text));
                        }
                    }
                }
            }
        }
    }
    out
}

fn atomic_write(path: &Path, data: &str) -> Result<(), String> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("file");
    let tmp = parent.join(format!(".{fname}.inkling.undo.{}.tmp", std::process::id()));
    std::fs::write(&tmp, data).map_err(|e| format!("write tmp {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), path.display())
    })
}

/// Restore the snapshot's previous contents atomically, or remove the file if it was newly created.
pub fn restore_snapshot(snap: &EditSnapshot) -> Result<(), String> {
    match &snap.previous {
        Some(prev) => atomic_write(&snap.canonical_path, prev),
        None => {
            if snap.canonical_path.exists() {
                std::fs::remove_file(&snap.canonical_path).map_err(|e| {
                    format!("remove {}: {e}", snap.canonical_path.display())
                })?;
            }
            Ok(())
        }
    }
}

/// Pop the most recent snapshot and undo it, notifying the shadow store so the index reflects the
/// change. Returns a human-readable report of what was undone.
pub fn undo_latest(
    history: &mut EditHistory,
    shadow: Option<&mut ShadowStore>,
) -> Result<String, String> {
    let snap = history
        .pop()
        .ok_or_else(|| "nothing to undo (history is empty)".to_string())?;

    restore_snapshot(&snap)?;

    if let Some(st) = shadow {
        // If the file no longer exists (new-file undo) this removes it from tracking; otherwise
        // marks it stale and prioritizes re-indexing.
        let _ = st.mark_modified_and_prioritize(&snap.rel_path);
    }

    let action = if snap.previous.is_none() {
        "removed newly created file"
    } else {
        "restored previous contents"
    };
    Ok(format!(
        "undid {} on {} — {action} ({} line{} in new version)",
        snap.tool,
        snap.rel_path,
        snap.new.lines().count(),
        if snap.new.lines().count() == 1 { "" } else { "s" }
    ))
}
