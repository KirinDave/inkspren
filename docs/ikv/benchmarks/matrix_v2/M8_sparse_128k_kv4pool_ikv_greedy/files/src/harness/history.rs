//! In-memory edit history & undo stack for the TUI harness.
//!
//! Zero-dependency: snapshots are plain `String`s kept in a LIFO `Vec`.

use std::path::PathBuf;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EditSnapshot {
    pub canonical_path: PathBuf,
    pub rel_path: String,
    pub tool: String,
    /// Previous contents; `None` means the file did not previously exist.
    pub prev: Option<String>,
    pub new: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiffLine {
    Removed { line_no: usize, text: String },
    Added { line_no: usize, text: String },
    Context { line_no: usize, text: String },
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

    pub fn last(&self) -> Option<&EditSnapshot> {
        self.stack.last()
    }

    pub fn clear(&mut self) {
        self.stack.clear();
    }

    pub fn len(&self) -> usize {
        self.stack.len()
    }

    pub fn is_empty(&self) -> bool {
        self.stack.is_empty()
    }
}

/// Compute a simple line-based diff between previous and new contents.
pub fn diff_lines(prev: Option<&str>, new: &str) -> Vec<DiffLine> {
    let new_lines: Vec<&str> = new.lines().collect();
    let Some(prev_str) = prev else {
        return new_lines
            .iter()
            .enumerate()
            .map(|(i, l)| DiffLine::Added {
                line_no: i + 1,
                text: l.to_string(),
            })
            .collect();
    };
    let prev_lines: Vec<&str> = prev_str.lines().collect();

    // Guard against pathological LCS blowup on huge files.
    if prev_lines.len() > 2000 || new_lines.len() > 2000 {
        let mut out = Vec::new();
        for (i, l) in prev_lines.iter().enumerate() {
            out.push(DiffLine::Removed {
                line_no: i + 1,
                text: l.to_string(),
            });
        }
        for (i, l) in new_lines.iter().enumerate() {
            out.push(DiffLine::Added {
                line_no: i + 1,
                text: l.to_string(),
            });
        }
        return out;
    }

    let n = prev_lines.len();
    let m = new_lines.len();
    let mut dp = vec![vec![0usize; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i][j] = if prev_lines[i] == new_lines[j] {
                dp[i + 1][j + 1] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }

    let mut out = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < n && j < m {
        if prev_lines[i] == new_lines[j] {
            out.push(DiffLine::Context {
                line_no: j + 1,
                text: new_lines[j].to_string(),
            });
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            out.push(DiffLine::Removed {
                line_no: i + 1,
                text: prev_lines[i].to_string(),
            });
            i += 1;
        } else {
            out.push(DiffLine::Added {
                line_no: j + 1,
                text: new_lines[j].to_string(),
            });
            j += 1;
        }
    }
    while i < n {
        out.push(DiffLine::Removed {
            line_no: i + 1,
            text: prev_lines[i].to_string(),
        });
        i += 1;
    }
    while j < m {
        out.push(DiffLine::Added {
            line_no: j + 1,
            text: new_lines[j].to_string(),
        });
        j += 1;
    }
    out
}

/// Render a readable diff for the most recent snapshot.
pub fn format_diff(snap: &EditSnapshot) -> String {
    let mut out = String::new();
    let header = match &snap.prev {
        Some(_) => format!("diff {} ({})", snap.rel_path, snap.tool),
        None => format!("diff {} ({}, new file)", snap.rel_path, snap.tool),
    };
    out.push_str(&header);
    out.push('\n');
    for line in diff_lines(snap.prev.as_deref(), &snap.new) {
        match line {
            DiffLine::Removed { line_no, text } => {
                out.push_str(&format!("-{line_no:>5} | {text}\n"));
            }
            DiffLine::Added { line_no, text } => {
                out.push_str(&format!("+{line_no:>5} | {text}\n"));
            }
            DiffLine::Context { line_no, text } => {
                out.push_str(&format!("  {line_no:>5} | {text}\n"));
            }
        }
    }
    out
}

/// Restore a snapshot's previous contents. Returns a human-readable report.
pub fn restore_snapshot(snap: &EditSnapshot) -> Result<String, String> {
    match &snap.prev {
        Some(prev) => {
            std::fs::write(&snap.canonical_path, prev.as_bytes())
                .map_err(|e| format!("restore {}: {e}", snap.canonical_path.display()))?;
            Ok(format!("restored {} ({} bytes)", snap.rel_path, prev.len()))
        }
        None => {
            match std::fs::remove_file(&snap.canonical_path) {
                Ok(()) => Ok(format!("removed newly created {}", snap.rel_path)),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    Ok(format!("{} already absent", snap.rel_path))
                }
                Err(e) => Err(format!("remove {}: {e}", snap.canonical_path.display())),
            }
        }
    }
}

/// Build a snapshot from a file's previous and new contents.
pub fn make_snapshot(
    canonical_path: PathBuf,
    rel_path: String,
    tool: &str,
    prev: Option<String>,
    new: String,
) -> EditSnapshot {
    EditSnapshot {
        canonical_path,
        rel_path,
        tool: tool.to_string(),
        prev,
        new,
    }
}

