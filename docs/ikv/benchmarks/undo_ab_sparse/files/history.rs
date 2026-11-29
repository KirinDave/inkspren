//! In-memory edit history & undo stack for the TUI harness.
//!
//! A snapshot is recorded before every successful `edit_file` / `write_file` tool execution.
//! The stack is LIFO; `/diff` renders the most recent snapshot and `/undo` restores it.

use crate::harness::shadow::ShadowStore;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug)]
pub struct EditSnapshot {
    pub rel_path: String,
    pub canonical_path: PathBuf,
    pub tool_name: String,
    /// `None` means the file did not previously exist.
    pub previous: Option<String>,
    pub new_contents: String,
}

/// Render a readable line diff: `-` removed, `+` added, with line numbers.
pub fn render_diff(previous: Option<&str>, new: &str) -> String {
    let old_lines: Vec<&str> = previous.map(|s| s.lines().collect()).unwrap_or_default();
    let new_lines: Vec<&str> = new.lines().collect();

    // Fast path: brand-new file.
    if previous.is_none() {
        let mut out = String::new();
        for (i, line) in new_lines.iter().enumerate() {
            out.push_str(&format!("+ {:>4} | {}\n", i + 1, line));
        }
        return out;
    }

    let n = old_lines.len();
    let m = new_lines.len();
    let mut dp: Vec<Vec<usize>> = vec![vec![0usize; m + 2]; n + 2];
    for i in (1..=n).rev() {
        for j in (1..=m).rev() {
            if old_lines[i - 1] == new_lines[j - 1] {
                dp[i][j] = dp[i + 1][j + 1] + 1;
            } else {
                dp[i][j] = dp[i + 1][j].max(dp[i][j + 1]);
            }
        }
    }

    let mut out = String::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < n && j < m {
        if old_lines[i] == new_lines[j] {
            out.push_str(&format!("  {:>4} | {}\n", j + 1, new_lines[j]));
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            out.push_str(&format!("- {:>4} | {}\n", i + 1, old_lines[i]));
            i += 1;
        } else {
            out.push_str(&format!("+ {:>4} | {}\n", j + 1, new_lines[j]));
            j += 1;
        }
    }
    while i < n {
        out.push_str(&format!("- {:>4} | {}\n", i + 1, old_lines[i]));
        i += 1;
    }
    while j < m {
        out.push_str(&format!("+ {:>4} | {}\n", j + 1, new_lines[j]));
        j += 1;
    }
    out
}

pub struct History {
    workdir: PathBuf,
    shadow: Arc<Mutex<ShadowStore>>,
    stack: Vec<EditSnapshot>,
}

impl History {
    pub fn new(workdir: PathBuf, shadow: Arc<Mutex<ShadowStore>>) -> Self {
        Self {
            workdir,
            shadow,
            stack: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.stack.is_empty()
    }

    pub fn record(
        &mut self,
        rel_path: String,
        canonical_path: PathBuf,
        tool_name: &str,
        previous: Option<String>,
        new_contents: String,
    ) {
        self.stack.push(EditSnapshot {
            rel_path,
            canonical_path,
            tool_name: tool_name.to_string(),
            previous,
            new_contents: new_contents,
        });
    }

    pub fn clear(&mut self) {
        self.stack.clear();
    }

    pub fn diff_latest(&self) -> Option<String> {
        self.stack.last().map(|snap| {
            let mut out = format!("--- {} ({}) ---\n", snap.rel_path, snap.tool_name);
            out.push_str(&render_diff(snap.previous.as_deref(), &snap.new_contents));
            out
        })
    }

    /// Pop the most recent snapshot, restore previous contents (or remove the newly created
    /// file if it did not previously exist), and notify ShadowStore. Returns a report line.
    pub fn undo_latest(&mut self) -> String {
        let Some(snap) = self.stack.pop() else {
            return "Nothing to undo (history empty).".to_string();
        };
        let rel = snap.rel_path.clone();
        match snap.previous {
            Some(prev) => {
                if let Err(e) = std::fs::write(&snap.canonical_path, prev.as_bytes()) {
                    return format!("Undo failed for {}: {e}", rel);
                }
                if let Some(ref rel_str) = rel_opt(&self.workdir, &snap.canonical_path) {
                    if let Ok(mut s) = self.shadow.lock() {
                        let _ = s.mark_modified_and_prioritize(&rel_str);
                    }
                }
                format!("Undid {} on {} (restored previous contents).", snap.tool_name, rel)
            }
            None => {
                let _ = std::fs::remove_file(&snap.canonical_path);
                if let Some(ref rel_str) = rel_opt(&self.workdir, &snap.canonical_path) {
                    if let Ok(mut s) = self.shadow.lock() {
                        let _ = s.mark_deleted(rel_str);
                    }
                }
                format!("Undid {} on {} (removed newly created file).", snap.tool_name, rel)
            }
        }
    }
}

fn rel_opt(workdir: &Path, abs: &Path) -> Option<String> {
    abs.strip_prefix(workdir)
        .ok()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
}
