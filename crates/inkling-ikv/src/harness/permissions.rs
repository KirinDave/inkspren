//! Strict canonical-path permission policy for the `inkling-ikv` coding-agent harness.
//!
//! Policy contract:
//! - `edit_file` / `write_file` strictly inside canonical `workdir` AND outside `.git/` and
//!   `.shadow-ikv/` (and configured shadow dir): **Auto-allowed**.
//! - Read-only workspace inspection (`read_file`, `list_files`, `search_files`) strictly inside
//!   canonical `workdir`: **Auto-allowed** by default, OR **prompted** when `--strict-edits-only`
//!   (`/strict`) is enabled.
//! - When OS-level macOS Seatbelt sandboxing (`sandbox_enabled = true`) is active:
//!   - `run_command` runs jailed to canonical `workdir` (no network, no external writes,
//!     `.git`/`.shadow-ikv` write-protected, secret dotdirs unreadable) and is **Auto-allowed**.
//!   - `delete_file` strictly inside `workdir` AND outside `.git/` / `.shadow-ikv/` is
//!     **Auto-allowed** unless `--strict-edits-only` is enabled.
//! - **ALWAYS prompt** (`[y] Allow once / [a] Allow for session / [n] Deny`) for:
//!   - Any shell command (`run_command`) when sandbox is OFF (`--no-sandbox` / `/sandbox off`)
//!   - Any file read/edit/write/delete outside canonical `workdir` (including `../` traversal and
//!     existing or broken symlink escapes!)
//!   - Any edit/write/delete inside `.git/` or `.shadow-ikv/` (or configured shadow dir)
//!   - Any `delete_file` when sandbox is OFF or `--strict-edits-only` is ON

use crate::harness::sandbox::{sandbox_exec_available, SandboxConfig};
use std::collections::HashSet;
use std::path::{Component, Path, PathBuf};

const MAX_SYMLINK_DEPTH: usize = 16;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SessionGrantKey {
    RunCommand(String),
    DeletePath(PathBuf),
    WriteProtectedOrExternal(PathBuf),
    ReadExternal(PathBuf),
    ReadStrictPath(PathBuf),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolAction {
    ReadFile { path: String },
    ListFiles { path: String },
    SearchFiles { path: String, pattern: String },
    EditFile { path: String, old_len: usize, new_len: usize },
    WriteFile { path: String, bytes: usize },
    DeleteFile { path: String },
    RunCommand { command: String },
}

impl ToolAction {
    pub fn tool_name(&self) -> &'static str {
        match self {
            ToolAction::ReadFile { .. } => "read_file",
            ToolAction::ListFiles { .. } => "list_files",
            ToolAction::SearchFiles { .. } => "search_files",
            ToolAction::EditFile { .. } => "edit_file",
            ToolAction::WriteFile { .. } => "write_file",
            ToolAction::DeleteFile { .. } => "delete_file",
            ToolAction::RunCommand { .. } => "run_command",
        }
    }

    pub fn display_target(&self) -> String {
        match self {
            ToolAction::ReadFile { path }
            | ToolAction::ListFiles { path }
            | ToolAction::DeleteFile { path } => path.clone(),
            ToolAction::SearchFiles { path, pattern } => format!("{path} (pattern: {pattern})"),
            ToolAction::EditFile {
                path,
                old_len,
                new_len,
            } => format!("{path} (-{old_len}/+{new_len} B)"),
            ToolAction::WriteFile { path, bytes } => format!("{path} ({bytes} B)"),
            ToolAction::RunCommand { command } => command.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PermissionDecision {
    AutoAllow {
        reason: String,
        resolved_path: Option<PathBuf>,
    },
    SessionAllow {
        reason: String,
        resolved_path: Option<PathBuf>,
    },
    RequirePrompt {
        reason: String,
        detail: String,
        session_key: SessionGrantKey,
        resolved_path: Option<PathBuf>,
    },
    Deny {
        reason: String,
    },
}

#[derive(Clone, Debug)]
pub struct PermissionPolicy {
    workdir_canon: PathBuf,
    shadow_canon: PathBuf,
    strict_edits_only: bool,
    sandbox_enabled: bool,
    read_only_tools: bool,
    session_grants: HashSet<SessionGrantKey>,
}

/// Resolve `raw_path` relative to `base_canon`, canonicalizing every existing prefix and following
/// both live AND broken symlinks while collapsing `.` and `..` so neither `../` traversals nor
/// symlink escapes can ever bypass containment checks.
pub fn canonicalize_with_ancestor(base_canon: &Path, raw_path: &str) -> Result<PathBuf, String> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return Err("empty path".to_string());
    }
    let p = Path::new(trimmed);
    let initial = if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_canon.join(p)
    };
    resolve_components_rec(&initial, 0)
}

fn resolve_components_rec(path: &Path, depth: usize) -> Result<PathBuf, String> {
    if depth > MAX_SYMLINK_DEPTH {
        return Err(format!("symlink loop while resolving {}", path.display()));
    }

    // Fast path: if the full path exists on disk, let the OS kernel resolve all symlinks and `..`.
    if let Ok(c) = std::fs::canonicalize(path) {
        return Ok(c);
    }

    let mut cur = PathBuf::new();
    let comps: Vec<Component<'_>> = path.components().collect();
    let mut i = 0usize;

    while i < comps.len() {
        match comps[i] {
            Component::Prefix(pre) => cur.push(pre.as_os_str()),
            Component::RootDir => cur.push(Component::RootDir.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                // Canonicalize current prefix first if it exists, then pop cleanly.
                if let Ok(c) = std::fs::canonicalize(&cur) {
                    cur = c;
                }
                cur.pop();
            }
            Component::Normal(seg) => {
                cur.push(seg);
                if let Ok(meta) = std::fs::symlink_metadata(&cur) {
                    if meta.file_type().is_symlink() {
                        if let Ok(c) = std::fs::canonicalize(&cur) {
                            cur = c;
                        } else {
                            // Broken symlink (target doesn't exist yet): follow its link target so
                            // writing through a dangling symlink outside workdir is STILL caught!
                            let target = std::fs::read_link(&cur).map_err(|e| {
                                format!("read_link {}: {e}", cur.display())
                            })?;
                            let parent = cur.parent().unwrap_or_else(|| Path::new("/"));
                            let mut next = if target.is_absolute() {
                                target
                            } else {
                                parent.join(target)
                            };
                            for rest in &comps[i + 1..] {
                                next.push(rest.as_os_str());
                            }
                            return resolve_components_rec(&next, depth + 1);
                        }
                    } else if let Ok(c) = std::fs::canonicalize(&cur) {
                        cur = c;
                    }
                }
            }
        }
        i += 1;
    }

    Ok(cur)
}

impl PermissionPolicy {
    #[allow(dead_code)]
    pub fn new(workdir: &Path, shadow_dir: &Path, strict_edits_only: bool) -> Result<Self, String> {
        Self::new_with_sandbox(workdir, shadow_dir, strict_edits_only, false)
    }

    pub fn new_with_sandbox(
        workdir: &Path,
        shadow_dir: &Path,
        strict_edits_only: bool,
        sandbox_enabled: bool,
    ) -> Result<Self, String> {
        if sandbox_enabled && !sandbox_exec_available() {
            return Err(
                "sandbox requested, but /usr/bin/sandbox-exec is unavailable on this host"
                    .to_string(),
            );
        }
        let workdir_canon = std::fs::canonicalize(workdir)
            .map_err(|e| format!("canonicalize workdir {}: {e}", workdir.display()))?;
        if !workdir_canon.is_dir() {
            return Err(format!("workdir is not a directory: {}", workdir_canon.display()));
        }
        let shadow_raw = shadow_dir.to_string_lossy();
        let shadow_canon = canonicalize_with_ancestor(&workdir_canon, &shadow_raw)?;
        Ok(Self {
            workdir_canon,
            shadow_canon,
            strict_edits_only,
            sandbox_enabled,
            read_only_tools: false,
            session_grants: HashSet::new(),
        })
    }

    pub fn workdir(&self) -> &Path {
        &self.workdir_canon
    }

    pub fn shadow_dir(&self) -> &Path {
        &self.shadow_canon
    }

    pub fn strict_edits_only(&self) -> bool {
        self.strict_edits_only
    }

    pub fn toggle_strict(&mut self) -> bool {
        self.strict_edits_only = !self.strict_edits_only;
        self.strict_edits_only
    }

    pub fn sandbox_enabled(&self) -> bool {
        self.sandbox_enabled
    }

    pub fn read_only_tools(&self) -> bool {
        self.read_only_tools
    }

    pub fn set_read_only_tools(&mut self, on: bool) {
        self.read_only_tools = on;
    }

    pub fn set_sandbox(&mut self, on: bool) -> Result<bool, String> {
        if on && !sandbox_exec_available() {
            return Err(
                "cannot enable sandbox: /usr/bin/sandbox-exec is unavailable on this host"
                    .to_string(),
            );
        }
        self.sandbox_enabled = on;
        Ok(self.sandbox_enabled)
    }

    pub fn sandbox_config(&self) -> Option<SandboxConfig> {
        if self.sandbox_enabled {
            Some(SandboxConfig {
                workdir_canon: self.workdir_canon.clone(),
                shadow_canon: self.shadow_canon.clone(),
                allow_network: false,
            })
        } else {
            None
        }
    }

    pub fn grant_session(&mut self, key: SessionGrantKey) {
        self.session_grants.insert(key);
    }

    pub fn resolve_canonical_path(&self, raw_path: &str) -> Result<PathBuf, String> {
        canonicalize_with_ancestor(&self.workdir_canon, raw_path)
    }

    /// True if `canon` is equal to or strictly inside `workdir_canon`.
    pub fn is_within_workdir(&self, canon: &Path) -> bool {
        canon.starts_with(&self.workdir_canon)
    }

    /// True if `canon` lies inside `.git/`, `.shadow-ikv/`, or the configured `shadow_canon` dir.
    pub fn is_protected_edit_dir(&self, canon: &Path) -> bool {
        if canon.starts_with(&self.shadow_canon) {
            return true;
        }
        if let Ok(rel) = canon.strip_prefix(&self.workdir_canon) {
            for comp in rel.components() {
                if let Component::Normal(s) = comp {
                    if s == ".git" || s == ".shadow-ikv" {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Relative POSIX-style path inside `workdir_canon`, if strictly inside.
    pub fn rel_to_workdir(&self, canon: &Path) -> Option<String> {
        let rel = canon.strip_prefix(&self.workdir_canon).ok()?;
        let s = rel.to_string_lossy().replace('\\', "/");
        if s.is_empty() {
            None
        } else {
            Some(s)
        }
    }

    pub fn evaluate(&self, action: &ToolAction) -> Result<PermissionDecision, String> {
        if self.read_only_tools
            && !matches!(
                action,
                ToolAction::ReadFile { .. } | ToolAction::ListFiles { .. }
            )
        {
            return Ok(PermissionDecision::Deny {
                reason: format!(
                    "tool '{}' is disabled in --notools mode (only list_files and read_file are allowed)",
                    action.tool_name()
                ),
            });
        }
        match action {
            ToolAction::EditFile { path, .. } | ToolAction::WriteFile { path, .. } => {
                let canon = self.resolve_canonical_path(path)?;
                let in_wd = self.is_within_workdir(&canon) && canon != self.workdir_canon;
                let protected = self.is_protected_edit_dir(&canon);
                if in_wd && !protected {
                    return Ok(PermissionDecision::AutoAllow {
                        reason: "in-workdir file edit".to_string(),
                        resolved_path: Some(canon),
                    });
                }
                let reason = if !in_wd {
                    "edit/write outside working directory".to_string()
                } else {
                    "edit/write inside protected directory (.git / .shadow-ikv)".to_string()
                };
                let key = SessionGrantKey::WriteProtectedOrExternal(canon.clone());
                if self.session_grants.contains(&key) {
                    return Ok(PermissionDecision::SessionAllow {
                        reason,
                        resolved_path: Some(canon),
                    });
                }
                Ok(PermissionDecision::RequirePrompt {
                    detail: format!("{} -> {}", action.tool_name(), canon.display()),
                    reason,
                    session_key: key,
                    resolved_path: Some(canon),
                })
            }

            ToolAction::ReadFile { path }
            | ToolAction::ListFiles { path }
            | ToolAction::SearchFiles { path, .. } => {
                let eff_path = if path.trim().is_empty() { "." } else { path.as_str() };
                let canon = self.resolve_canonical_path(eff_path)?;
                let in_wd = self.is_within_workdir(&canon);
                if !in_wd {
                    let key = SessionGrantKey::ReadExternal(canon.clone());
                    let reason = "read/inspect outside working directory".to_string();
                    if self.session_grants.contains(&key) {
                        return Ok(PermissionDecision::SessionAllow {
                            reason,
                            resolved_path: Some(canon),
                        });
                    }
                    return Ok(PermissionDecision::RequirePrompt {
                        detail: format!("{} -> {}", action.tool_name(), canon.display()),
                        reason,
                        session_key: key,
                        resolved_path: Some(canon),
                    });
                }
                if !self.strict_edits_only {
                    return Ok(PermissionDecision::AutoAllow {
                        reason: "in-workdir read".to_string(),
                        resolved_path: Some(canon),
                    });
                }
                let key = SessionGrantKey::ReadStrictPath(canon.clone());
                let reason = "strict edits-only mode requires approval for reads".to_string();
                if self.session_grants.contains(&key) {
                    return Ok(PermissionDecision::SessionAllow {
                        reason,
                        resolved_path: Some(canon),
                    });
                }
                Ok(PermissionDecision::RequirePrompt {
                    detail: format!("{} -> {}", action.tool_name(), canon.display()),
                    reason,
                    session_key: key,
                    resolved_path: Some(canon),
                })
            }

            ToolAction::DeleteFile { path } => {
                let canon = self.resolve_canonical_path(path)?;
                let in_wd = self.is_within_workdir(&canon) && canon != self.workdir_canon;
                let protected = self.is_protected_edit_dir(&canon);
                if self.sandbox_enabled && !self.strict_edits_only && in_wd && !protected {
                    return Ok(PermissionDecision::AutoAllow {
                        reason: "sandboxed in-workdir delete".to_string(),
                        resolved_path: Some(canon),
                    });
                }
                let key = SessionGrantKey::DeletePath(canon.clone());
                let reason = if !in_wd {
                    "delete_file outside working directory".to_string()
                } else if protected {
                    "delete_file inside protected directory (.git / .shadow-ikv)".to_string()
                } else if self.strict_edits_only {
                    "strict edits-only mode requires approval for deletes".to_string()
                } else {
                    "delete_file always requires approval (sandbox off)".to_string()
                };
                if self.session_grants.contains(&key) {
                    return Ok(PermissionDecision::SessionAllow {
                        reason,
                        resolved_path: Some(canon),
                    });
                }
                Ok(PermissionDecision::RequirePrompt {
                    detail: format!("delete_file -> {}", canon.display()),
                    reason,
                    session_key: key,
                    resolved_path: Some(canon),
                })
            }

            ToolAction::RunCommand { command } => {
                if self.sandbox_enabled {
                    return Ok(PermissionDecision::AutoAllow {
                        reason: "sandboxed shell (workdir-only, no-net)".to_string(),
                        resolved_path: None,
                    });
                }
                let key = SessionGrantKey::RunCommand(command.clone());
                let reason = "shell commands require approval (sandbox off)".to_string();
                if self.session_grants.contains(&key) {
                    return Ok(PermissionDecision::SessionAllow {
                        reason,
                        resolved_path: None,
                    });
                }
                Ok(PermissionDecision::RequirePrompt {
                    detail: command.clone(),
                    reason,
                    session_key: key,
                    resolved_path: None,
                })
            }
        }
    }
}
