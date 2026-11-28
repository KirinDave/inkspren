//! In-memory edit history & undo system for the TUI harness (zero external crates).

use std::path::{Path, PathBuf};

/// Snapshot of a single successful `edit_file` / `write_file` execution.
#[derive(Clone, Debug)]
pub struct EditRecord {
    pub canonical_path: PathBuf,
    pub relative_display: String,
    pub tool_name: String,
    /// Previous contents of the file, or `None` if the file did not exist before.
    pub previous_contents: Option<String>,
    pub new_contents: String,
}

#[derive(Default)]
pub struct EditHistory {
    stack: Vec<EditRecord>,
}

impl EditHistory {
    pub fn new() -> Self {
        Self { stack: Vec::new() }
    }

    pub fn record(&mut self, rec: EditRecord) {
        self.stack.push(rec);
    }

    pub fn pop(&mut self) -> Option<EditRecord> {
        self.stack.pop()
    }

    pub fn peek(&self) -> Option<&EditRecord> {
        self.stack.last()
    }

    pub fn is_empty(&self) -> bool {
        self.stack.is_empty()
    }

    pub fn clear(&mut self) {
        self.stack.clear();
    }

    /// Restore the snapshot atomically. If previous contents was `None`, removes the file.
    pub fn restore(&self, rec: &EditRecord) -> Result<(), String> {
        match &rec.previous_contents {
            Some(prev) => write_atomic_str(&rec.canonical_path, prev),
            None => {
                if rec.canonical_path.exists() {
                    std::fs::remove_file(&rec.canonical_path).map_err(|e| {
                        format!("remove {}: {e}", rec.canonical_path.display())
                    })?;
                }
                Ok(())
            }
        }
    }
}

fn write_atomic_str(path: &Path, contents: &str) -> Result<(), String> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("file");
    let tmp = parent.join(format!(".{fname}.undo.{}", std::process::id()));
    std::fs::write(&tmp, contents).map_err(|e| format!("write tmp {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), path.display())
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum DiffLine {
    Removed(usize, String), // old line number, text
    Added(usize, String),   // new line number, text
    Context(usize, String), // new line number, text
}

fn trim_common(old: &[String], new: &[String]) -> (usize, usize, usize) {
    let mut pre = 0usize;
    while pre < old.len() && pre < new.len() && old[pre] == new[pre] {
        pre += 1;
    }
    let mut suf = 0usize;
    while suf < old.len() - pre && suf < new.len() - pre && old[old.len() - 1 - suf] == new[new.len() - 1 - suf] {
        suf += 1;
    }
    (pre, old.len() - suf, new.len() - suf)
}

fn lcs_diff(old: &[String], new: &[String]) -> Vec<DiffLine> {
    let n = old.len();
    let m = new.len();
    if n == 0 && m == 0 {
        return Vec::new();
    }
    // Fallback for huge middles: mark everything as removed then added.
    if n * m > 2_000_000 {
        let mut out = Vec::new();
        for (i, l) in old.iter().enumerate() {
            out.push(DiffLine::Removed(i + 1, l.clone()));
        }
        for (j, l) in new.iter().enumerate() {
            out.push(DiffLine::Added(j + 1, l.clone()));
        }
        return out;
    }
    let mut dp = vec![vec![0usize; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            if old[i] == new[j] {
                dp[i][j] = dp[i + 1][j + 1] + 1;
            } else {
                dp[i][j] = dp[i + 1][j].max(dp[i][j + 1]);
            }
        }
    }
    let mut out = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < n && j < m {
        if old[i] == new[j] {
            out.push(DiffLine::Context(j + 1, old[i].clone()));
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            out.push(DiffLine::Removed(i + 1, old[i].clone()));
            i += 1;
        } else {
            out.push(DiffLine::Added(j + 1, new[j].clone()));
            j += 1;
        }
    }
    while i < n {
        out.push(DiffLine::Removed(i + 1, old[i].clone()));
        i += 1;
    }
    while j < m {
        out.push(DiffLine::Added(j + 1, new[j].clone()));
        j += 1;
    }
    out
}

/// Render a clean readable diff for the record.
pub fn format_diff(rec: &EditRecord) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "── {} on {} ──\n",
        rec.tool_name, rec.relative_display
    ));
    let old_lines: Vec<String> = match &rec.previous_contents {
        Some(s) => s.lines().map(|l| l.to_string()).collect(),
        None => Vec::new(),
    };
    let new_lines: Vec<String> = rec.new_contents.lines().map(|l| l.to_string()).collect();
    if rec.previous_contents.is_none() {
        out.push_str("(new file)\n");
    }
    let (pre, old_end, new_end) = trim_common(&old_lines, &new_lines);
    for i in 0..pre {
        out.push_str(&format!("  {:>5} | {}\n", i + 1, old_lines[i]));
    }
    for dl in lcs_diff(&old_lines[pre..old_end], &new_lines[pre..new_end]) {
        match dl {
            DiffLine::Removed(n, l) => out.push_str(&format!("- {:>5} | {l}\n", pre + n)),
            DiffLine::Added(n, l) => out.push_str(&format!("+ {:>5} | {l}\n", pre + n)),
            DiffLine::Context(n, l) => out.push_str(&format!("  {:>5} | {l}\n", pre + n)),
        }
    }
    let suffix = old_lines.len() - old_end;
    for k in 0..suffix {
        let old_n = old_end + 1 + k;
        let new_n = new_end + 1 + k;
        out.push_str(&format!("  {:>5} | {}\n", new_n, old_lines[old_end + k]));
        let _ = old_n;
    }
    out
}

/// Build a snapshot record for the given tool. `previous` is the read-before-write content.
pub fn make_record(
    canonical_path: PathBuf,
    relative_display: String,
    tool_name: &str,
    previous_contents: Option<String>,
    new_contents: String,
) -> EditRecord {
    EditRecord {
        canonical_path,
        relative_display,
        tool_name: tool_name.to_string(),
        previous_contents,
        new_contents,
    }
}

/// Try to read previous file contents: `None` if file doesn't exist, Err on read failure.
pub fn read_previous(path: &Path) -> Result<Option<String>, String> {
    if !path.exists() {
        return Ok(None);
    }
    std::fs::read_to_string(path)
        .map(Some)
        .map_err(|e| format!("read {}: {e}", path.display()))
}
