//! Zero-dependency split-pane ANSI TUI (`libc::termios` + `TIOCGWINSZ` + `libc::poll`) and
//! `--plain` line-based REPL fallback for the `inkling-ikv` coding-agent harness.
//!
//! Highlights:
//! - RAII `TerminalGuard` + global panic hook restoring terminal raw mode & alternate screen even
//!   under release `panic = "abort"`.
//! - Non-blocking `libc::poll` stdin (~30 ms tick) -> 60fps typing, scrolling, and permission
//!   modals without ever blocking on the GPU.
//! - Cooperative tool loop: permission modals and child shell commands execute on Thread 1 / a
//!   helper thread while Thread 2 keeps the GPU idle shadow compiler running!

use crate::harness::permissions::{PermissionDecision, PermissionPolicy, SessionGrantKey};
use crate::harness::shadow::{ShadowEntry, ShadowState, ShadowStore};
use crate::harness::telemetry::{fmt_bytes_compact, fmt_tok_compact, TokenTelemetry};
use crate::harness::tools::{
    exec_delete_file, exec_edit_file, exec_list_files, exec_read_file_text, exec_run_command,
    exec_search_files, exec_write_file, extract_tool_calls, parse_native_tool_call,
    strip_tool_call_blocks, CmdOutput, ParsedToolCall,
};
use crate::harness::worker::{
    ShadowWorkerStatus, ToolResultItem, WorkerCmd, WorkerEvent, WorkerHandle,
};
use std::collections::VecDeque;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const CMD_TIMEOUT_SECS: u64 = 120;

// =============================================================================
// In-Memory Edit History & Undo
// =============================================================================

/// One recorded edit/write: snapshot of the file before the tool ran and after.
#[derive(Clone, Debug)]
pub struct UndoEntry {
    pub canonical_path: PathBuf,
    pub rel_display: String,
    pub tool_name: String,
    /// Previous file contents; `None` means the file did not exist before the tool ran.
    pub previous: Option<String>,
    pub new_contents: String,
}

/// LIFO undo stack stored on `AgentApp`.
#[derive(Default, Debug)]
pub struct UndoStack {
    entries: Vec<UndoEntry>,
}

impl UndoStack {
    pub fn new() -> Self {
        Self { entries: Vec::new() }
    }
    pub fn push(&mut self, entry: UndoEntry) {
        self.entries.push(entry);
    }
    pub fn pop(&mut self) -> Option<UndoEntry> {
        self.entries.pop()
    }
    pub fn peek(&self) -> Option<&UndoEntry> {
        self.entries.last()
    }
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Read the current contents of `path`; returns `None` if it does not exist.
pub fn read_previous_contents(path: &std::path::Path) -> Option<String> {
    std::fs::read_to_string(path).ok()
}

/// Apply a recorded undo: restore previous contents atomically (or remove the file if it was
/// created by the recorded edit/write).
pub fn undo_entry_apply(entry: &UndoEntry) -> Result<(), String> {
    match &entry.previous {
        Some(contents) => {
            crate::harness::tools::write_atomic(&entry.canonical_path, contents.as_bytes())
        }
        None => {
            if entry.canonical_path.exists() {
                std::fs::remove_file(&entry.canonical_path)
                    .map_err(|e| format!("remove {}: {e}", entry.canonical_path.display()))?;
            }
            Ok(())
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum DiffLine {
    Kept { old_no: usize, new_no: usize, text: String },
    Removed { old_no: usize, text: String },
    Added { new_no: usize, text: String },
}

const MAX_DIFF_LINES: usize = 400;

/// Simple LCS-based line diff (capped at MAX_DIFF_LINES per side).
fn compute_diff(previous: Option<&str>, new: &str) -> Vec<DiffLine> {
    let old: Vec<&str> = previous.map(|p| p.lines().collect()).unwrap_or_default();
    let new_v: Vec<&str> = new.lines().collect();
    if old.len() > MAX_DIFF_LINES || new_v.len() > MAX_DIFF_LINES {
        // Fallback for very large files: naive full replace.
        let mut out = Vec::new();
        for (i, l) in old.iter().enumerate() {
            out.push(DiffLine::Removed { old_no: i + 1, text: l.to_string() });
        }
        for (i, l) in new_v.iter().enumerate() {
            out.push(DiffLine::Added { new_no: i + 1, text: l.to_string() });
        }
        return out;
    }
    let n = old.len();
    let m = new_v.len();
    let mut dp = vec![vec![0usize; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i][j] = if old[i] == new_v[j] {
                dp[i + 1][j + 1] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }
    let mut out = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < n && j < m {
        if old[i] == new_v[j] {
            out.push(DiffLine::Kept { old_no: i + 1, new_no: j + 1, text: old[i].to_string() });
            i += 1; j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            out.push(DiffLine::Removed { old_no: i + 1, text: old[i].to_string() });
            i += 1;
        } else {
            out.push(DiffLine::Added { new_no: j + 1, text: new_v[j].to_string() });
            j += 1;
        }
    }
    while i < n {
        out.push(DiffLine::Removed { old_no: i + 1, text: old[i].to_string() });
        i += 1;
    }
    while j < m {
        out.push(DiffLine::Added { new_no: j + 1, text: new_v[j].to_string() });
        j += 1;
    }
    out
}

/// Format a readable diff for a recorded edit/write. `None` previous = newly created file.
pub fn format_diff(entry: &UndoEntry) -> String {
    let mut out = String::new();
    let header_tool = entry.tool_name.as_str();
    out.push_str(&format!("Diff ({} · {}):
", header_tool, entry.rel_display));
    if entry.previous.is_none() {
        out.push_str("  (new file)
");
    }
    for line in compute_diff(entry.previous.as_deref(), &entry.new_contents) {
        match line {
            DiffLine::Kept { old_no, new_no, text } => {
                out.push_str(&format!("  {:>5} | {:>5} | {text}
", old_no, new_no));
            }
            DiffLine::Removed { old_no, text } => {
                out.push_str(&format!("- {:>5} | {text}
", old_no));
            }
            DiffLine::Added { new_no, text } => {
                out.push_str(&format!("+ {:>5} | {text}
", new_no));
            }
        }
    }
    out
}

// =============================================================================
// RAII TerminalGuard + Panic-Safe Restoration (`panic = "abort"` safe!)
// =============================================================================

static ORIG_TERMIOS: Mutex<Option<libc::termios>> = Mutex::new(None);
static IN_ALT_SCREEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn restore_terminal_now() {
    if let Ok(mut guard) = ORIG_TERMIOS.lock() {
        if let Some(orig) = guard.take() {
            unsafe {
                libc::tcsetattr(libc::STDIN_FILENO, libc::TCSAFLUSH, &orig);
            }
        }
    }
    if IN_ALT_SCREEN.swap(false, std::sync::atomic::Ordering::SeqCst) {
        let mut out = io::stdout();
        let _ = out.write_all(b"\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l");
        let _ = out.flush();
    }
}

pub struct TerminalGuard;

impl TerminalGuard {
    pub fn enter() -> Result<Self, String> {
        let mut orig: libc::termios = unsafe { std::mem::zeroed() };
        if unsafe { libc::tcgetattr(libc::STDIN_FILENO, &mut orig) } != 0 {
            return Err("tcgetattr failed on stdin".to_string());
        }

        let mut raw = orig;
        raw.c_iflag &= !(libc::BRKINT | libc::ICRNL | libc::INPCK | libc::ISTRIP | libc::IXON);
        raw.c_cflag |= libc::CS8;
        raw.c_lflag &= !(libc::ECHO | libc::ICANON | libc::IEXTEN | libc::ISIG);
        raw.c_cc[libc::VMIN] = 0;
        raw.c_cc[libc::VTIME] = 0;

        if let Ok(mut guard) = ORIG_TERMIOS.lock() {
            *guard = Some(orig);
        }

        let prev_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            restore_terminal_now();
            prev_hook(info);
        }));

        if unsafe { libc::tcsetattr(libc::STDIN_FILENO, libc::TCSAFLUSH, &raw) } != 0 {
            return Err("tcsetattr(raw) failed on stdin".to_string());
        }

        IN_ALT_SCREEN.store(true, std::sync::atomic::Ordering::SeqCst);
        let mut out = io::stdout();
        let _ = out.write_all(b"\x1b[?1049h\x1b[?7l\x1b[2J\x1b[H");
        let _ = out.flush();
        Ok(Self)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        restore_terminal_now();
    }
}

pub fn is_interactive_tty() -> bool {
    unsafe { libc::isatty(libc::STDIN_FILENO) != 0 && libc::isatty(libc::STDOUT_FILENO) != 0 }
}

fn term_size() -> (usize, usize) {
    let mut ws: libc::winsize = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut ws) };
    if rc == 0 && ws.ws_col >= 40 && ws.ws_row >= 12 {
        (ws.ws_col as usize, ws.ws_row as usize)
    } else {
        (100, 30)
    }
}

// =============================================================================
// Non-Blocking `libc::poll` Keyboard Input Decoder
// =============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
enum KeyEvent {
    Char(char),
    Enter,
    Backspace,
    Delete,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    PageUp,
    PageDown,
    AltUp,
    AltDown,
    CtrlC,
    CtrlD,
    CtrlL,
    CtrlU,
    CtrlK,
    CtrlW,
    Esc,
}

fn read_stdin_byte_timeout(timeout_ms: i32) -> Option<u8> {
    let mut pfd = libc::pollfd {
        fd: libc::STDIN_FILENO,
        events: libc::POLLIN,
        revents: 0,
    };
    let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
    if rc <= 0 || (pfd.revents & libc::POLLIN) == 0 {
        return None;
    }
    let mut b = 0u8;
    let n = unsafe { libc::read(libc::STDIN_FILENO, &mut b as *mut u8 as *mut _, 1) };
    if n == 1 { Some(b) } else { None }
}

fn poll_key(timeout_ms: i32) -> Option<KeyEvent> {
    let b0 = read_stdin_byte_timeout(timeout_ms)?;
    match b0 {
        0x03 => Some(KeyEvent::CtrlC),
        0x04 => Some(KeyEvent::CtrlD),
        0x01 => Some(KeyEvent::Home),
        0x05 => Some(KeyEvent::End),
        0x0b => Some(KeyEvent::CtrlK),
        0x0c => Some(KeyEvent::CtrlL),
        0x15 => Some(KeyEvent::CtrlU),
        0x17 => Some(KeyEvent::CtrlW),
        b'\r' | b'\n' => Some(KeyEvent::Enter),
        0x7f | 0x08 => Some(KeyEvent::Backspace),
        0x1b => {
            let Some(b1) = read_stdin_byte_timeout(8) else {
                return Some(KeyEvent::Esc);
            };
            if b1 == b'[' {
                let mut seq = Vec::new();
                while let Some(b) = read_stdin_byte_timeout(8) {
                    seq.push(b);
                    if (0x40..=0x7e).contains(&b) || seq.len() >= 10 {
                        break;
                    }
                }
                match seq.as_slice() {
                    b"A" => Some(KeyEvent::Up),
                    b"B" => Some(KeyEvent::Down),
                    b"C" => Some(KeyEvent::Right),
                    b"D" => Some(KeyEvent::Left),
                    b"H" | b"1~" => Some(KeyEvent::Home),
                    b"F" | b"4~" => Some(KeyEvent::End),
                    b"3~" => Some(KeyEvent::Delete),
                    b"5~" => Some(KeyEvent::PageUp),
                    b"6~" => Some(KeyEvent::PageDown),
                    b"1;3A" | b"1;9A" => Some(KeyEvent::AltUp),
                    b"1;3B" | b"1;9B" => Some(KeyEvent::AltDown),
                    _ => None,
                }
            } else if b1 == 0x1b {
                // macOS Terminal.app Option+Up/Down sends ESC ESC [ A / B
                if read_stdin_byte_timeout(8) == Some(b'[') {
                    match read_stdin_byte_timeout(8) {
                        Some(b'A') => Some(KeyEvent::AltUp),
                        Some(b'B') => Some(KeyEvent::AltDown),
                        _ => Some(KeyEvent::Esc),
                    }
                } else {
                    Some(KeyEvent::Esc)
                }
            } else if b1 == b'O' {
                match read_stdin_byte_timeout(8) {
                    Some(b'H') => Some(KeyEvent::Home),
                    Some(b'F') => Some(KeyEvent::End),
                    _ => None,
                }
            } else {
                Some(KeyEvent::Esc)
            }
        }
        b if b >= 0x20 => {
            // Decode UTF-8 multi-byte character if needed
            let mut bytes = vec![b];
            let need = if b < 0x80 {
                1
            } else if b & 0xE0 == 0xC0 {
                2
            } else if b & 0xF0 == 0xE0 {
                3
            } else if b & 0xF8 == 0xF0 {
                4
            } else {
                1
            };
            for _ in 1..need {
                if let Some(nx) = read_stdin_byte_timeout(5) {
                    bytes.push(nx);
                }
            }
            std::str::from_utf8(&bytes)
                .ok()
                .and_then(|s| s.chars().next())
                .map(KeyEvent::Char)
        }
        _ => None,
    }
}

// =============================================================================
// Transcript, Permission Modal & Agent App State
// =============================================================================

#[derive(Clone, Debug)]
enum LineStyle {
    User,
    Assistant,
    Thinking,
    System,
    Error,
    ToolHeader,
    ToolBody,
    BadgeAllow,
    BadgeSession,
    BadgeDeny,
    IkvHit,
}

#[derive(Clone, Debug)]
struct TranscriptLine {
    style: LineStyle,
    text: String,
}

#[derive(Clone, Debug)]
struct MountedFileRecord {
    rel_path: String,
    tokens: usize,
    stitch_ms: f64,
}

#[derive(Clone, Debug)]
struct PendingPermission {
    call: ParsedToolCall,
    reason: String,
    detail: String,
    session_key: SessionGrantKey,
    resolved_path: Option<PathBuf>,
    for_slash_mount: bool,
}

struct RunningCommand {
    command: String,
    rx: Receiver<Result<CmdOutput, String>>,
    started: Instant,
}

struct TranscriptRecorder {
    path: PathBuf,
    file: std::fs::File,
}

impl TranscriptRecorder {
    fn open(
        shadow_dir: &std::path::Path,
        workdir_name: &str,
        model_short: &str,
        kv_mode_label: &str,
        effort: f32,
        max_ctx: usize,
    ) -> Option<Self> {
        let dir = shadow_dir.join("transcripts");
        std::fs::create_dir_all(&dir).ok()?;
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let path = dir.join(format!("session_{ts}.md"));
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .ok()?;
        let _ = writeln!(
            file,
            "# inkling-ikv Session Transcript\n\n\
             - **Workspace**: `{workdir_name}`\n\
             - **Model**: `{model_short}`\n\
             - **KV Backend**: `{kv_mode_label}` (ctx `{max_ctx}`)\n\
             - **Effort**: `{effort}`\n\
             - **Started (Unix)**: `{ts}`\n\n---\n"
        );
        let _ = file.flush();
        Some(Self { path, file })
    }

    fn record(&mut self, style: &LineStyle, text: &str) {
        let line = match style {
            LineStyle::User => format!("\n## User\n\n> {text}\n"),
            LineStyle::Thinking => format!("\n*{text}*\n"),
            LineStyle::Assistant => format!("\n{text}\n"),
            LineStyle::ToolHeader => format!("- `{text}`"),
            LineStyle::ToolBody => format!("  - `{text}`"),
            LineStyle::BadgeAllow | LineStyle::BadgeSession | LineStyle::BadgeDeny => {
                format!("- **{text}**")
            }
            LineStyle::IkvHit => format!("- **{text}**"),
            LineStyle::Error => format!("- **ERROR**: `{text}`"),
            LineStyle::System => format!("<!-- {text} -->"),
        };
        let _ = writeln!(self.file, "{line}");
        let _ = self.file.flush();
    }
}

struct AgentApp {
    workdir_name: String,
    model_short: String,
    kv_mode_label: String,
    effort: f32,
    policy: PermissionPolicy,
    shadow: Arc<Mutex<ShadowStore>>,
    worker: WorkerHandle,
    recorder: Option<TranscriptRecorder>,

    transcript: Vec<TranscriptLine>,
    scroll_offset: usize, // lines scrolled UP from bottom (0 = pinned to bottom)
    mounted_files: Vec<MountedFileRecord>,
    telemetry: TokenTelemetry,
    shadow_status: ShadowWorkerStatus,

    // Active generation & agent tool loop state
    generating: bool,
    live_thinking: String,
    live_text: String,
    tool_turns_this_prompt: usize,
    pending_tools: VecDeque<ParsedToolCall>,
    batch_results: Vec<ToolResultItem>,
    pending_modal: Option<PendingPermission>,
    running_cmd: Option<RunningCommand>,

    // Edit history & undo stack (LIFO)
    undo: UndoStack,

    // Input line editor & history
    input: String,
    cursor_char: usize,
    history: Vec<String>,
    history_idx: Option<usize>,

    last_rescan: Instant,
    should_quit: bool,
    plain_mode: bool,
}

impl AgentApp {
    #[allow(clippy::too_many_arguments)]
    fn new(
        workdir_name: String,
        model_short: String,
        kv_mode_label: String,
        effort: f32,
        max_ctx: usize,
        policy: PermissionPolicy,
        shadow: Arc<Mutex<ShadowStore>>,
        worker: WorkerHandle,
        plain_mode: bool,
    ) -> Self {
        let recorder = TranscriptRecorder::open(
            policy.shadow_dir(),
            &workdir_name,
            &model_short,
            &kv_mode_label,
            effort,
            max_ctx,
        );
        let transcript_hint = recorder
            .as_ref()
            .map(|r| format!(" · log: {}", r.path.display()))
            .unwrap_or_default();
        let mut app = Self {
            workdir_name,
            model_short,
            kv_mode_label: kv_mode_label.clone(),
            effort,
            policy,
            shadow,
            worker,
            recorder,
            transcript: Vec::new(),
            scroll_offset: 0,
            mounted_files: Vec::new(),
            telemetry: TokenTelemetry::new(max_ctx),
            shadow_status: ShadowWorkerStatus::Idle,
            generating: false,
            live_thinking: String::new(),
            live_text: String::new(),
            tool_turns_this_prompt: 0,
            undo: UndoStack::new(),
            pending_tools: VecDeque::new(),
            batch_results: Vec::new(),
            pending_modal: None,
            running_cmd: None,
            input: String::new(),
            cursor_char: 0,
            history: Vec::new(),
            history_idx: None,
            last_rescan: Instant::now(),
            should_quit: false,
            plain_mode,
        };
        let mode_desc = if app.policy.strict_edits_only() {
            "STRICT edits-only (reads + shells + external writes prompt)"
        } else {
            "AUTO-EDIT + AUTO-READ in workdir (shells, deletes, .git/.shadow-ikv & escapes prompt)"
        };
        app.push_line(
            LineStyle::System,
            format!("Ready [{kv_mode_label}] · policy: {mode_desc}{transcript_hint} · type /help"),
        );
        app
    }

    fn push_line(&mut self, style: LineStyle, text: impl Into<String>) {
        let s = text.into();
        if let Some(rec) = self.recorder.as_mut() {
            rec.record(&style, &s);
        }
        if self.plain_mode {
            match style {
                LineStyle::User => println!("\n> {s}"),
                LineStyle::Assistant => println!("{s}"),
                LineStyle::Thinking => println!("  [thinking] {s}"),
                LineStyle::System => println!("[harness] {s}"),
                LineStyle::Error => eprintln!("[error] {s}"),
                LineStyle::ToolHeader => println!("  -- {s}"),
                LineStyle::ToolBody => println!("     {s}"),
                LineStyle::BadgeAllow => println!("  [AUTO-ALLOW] {s}"),
                LineStyle::BadgeSession => println!("  [SESSION-ALLOW] {s}"),
                LineStyle::BadgeDeny => println!("  [DENIED] {s}"),
                LineStyle::IkvHit => println!("  {s}"),
            }
            let _ = io::stdout().flush();
        }
        for line in s.split('\n') {
            self.transcript.push(TranscriptLine {
                style: style.clone(),
                text: line.to_string(),
            });
        }
        if self.transcript.len() > 4000 {
            let drain = self.transcript.len() - 3000;
            self.transcript.drain(..drain);
        }
    }

    fn is_busy(&self) -> bool {
        self.generating
            || self.pending_modal.is_some()
            || self.running_cmd.is_some()
            || !self.pending_tools.is_empty()
    }

    fn drain_worker_events(&mut self) -> bool {
        let mut changed = false;
        while let Ok(evt) = self.worker.evt_rx.try_recv() {
            changed = true;
            match evt {
                WorkerEvent::Ready { .. } => {}
                WorkerEvent::InitError(e) => {
                    self.push_line(LineStyle::Error, e);
                }
                WorkerEvent::ShadowStatus(st) => {
                    self.shadow_status = st;
                }
                WorkerEvent::ShadowFilePacked {
                    rel_path,
                    tokens,
                    disk_bytes,
                    ms,
                } => {
                    // Subtle telemetry update in plain mode; in TUI sidebar updates live!
                    if self.plain_mode {
                        self.push_line(
                            LineStyle::System,
                            format!(
                                "shadow packed {rel_path} ({tokens} tok, {}, {:.0} ms)",
                                fmt_bytes_compact(disk_bytes),
                                ms
                            ),
                        );
                    }
                }
                WorkerEvent::Telemetry(t) => {
                    self.telemetry = t;
                }
                WorkerEvent::IkvMounted {
                    rel_path,
                    tokens,
                    stitch_ms,
                    disk_bytes,
                    from_tool,
                } => {
                    if !self.mounted_files.iter().any(|m| m.rel_path == rel_path) {
                        self.mounted_files.push(MountedFileRecord {
                            rel_path: rel_path.clone(),
                            tokens,
                            stitch_ms,
                        });
                    }
                    let origin = if from_tool { "read_file" } else { "/mount" };
                    self.push_line(
                        LineStyle::IkvHit,
                        format!(
                            "⚡ .ikv HIT ({stitch_ms:.1} ms · {tokens} tok · {}) [{origin}: {rel_path}]",
                            fmt_bytes_compact(disk_bytes)
                        ),
                    );
                }
                WorkerEvent::StreamStart => {
                    self.generating = true;
                    self.live_thinking.clear();
                    self.live_text.clear();
                }
                WorkerEvent::StreamDelta { thinking, text } => {
                    if !thinking.is_empty() {
                        self.live_thinking.push_str(&thinking);
                    }
                    if !text.is_empty() {
                        self.live_text.push_str(&text);
                    }
                }
                WorkerEvent::TurnComplete {
                    thinking,
                    text,
                    native_tool_calls,
                    gen_toks,
                    gen_tps,
                    ttft_ms,
                    cancelled,
                    hit_max_new,
                } => {
                    self.generating = false;
                    self.live_thinking.clear();
                    self.live_text.clear();

                    if !thinking.is_empty() {
                        let preview = single_line_preview(&thinking, 120);
                        self.push_line(
                            LineStyle::Thinking,
                            format!("thinking ({} chars): {preview}", thinking.len()),
                        );
                    }

                    let mut parsed_calls = Vec::new();
                    if !cancelled {
                        for (hint, payload) in native_tool_calls {
                            parsed_calls.push(parse_native_tool_call(&hint, &payload));
                        }
                        parsed_calls.extend(extract_tool_calls(&text));
                    }

                    let prose = strip_tool_call_blocks(&text);
                    if !prose.is_empty() {
                        self.push_line(LineStyle::Assistant, prose);
                    }

                    let tag = if cancelled {
                        "stopped"
                    } else if hit_max_new {
                        "truncated (hit -n)"
                    } else {
                        "done"
                    };
                    self.push_line(
                        LineStyle::System,
                        format!(
                            "{tag} · TTFT {ttft_ms:.0} ms · {gen_toks} tok @ {gen_tps:.1} tok/s"
                        ),
                    );

                    if !parsed_calls.is_empty() {
                        self.tool_turns_this_prompt += 1;
                        self.batch_results.clear();
                        for res in parsed_calls {
                            match res {
                                Ok(call) => self.pending_tools.push_back(call),
                                Err(err) => {
                                    let msg = if hit_max_new {
                                        format!(
                                            "tool_call truncated at {gen_toks}-token output limit before </tool_call> ({err})"
                                        )
                                    } else {
                                        format!("malformed tool_call: {err}")
                                    };
                                    self.push_line(LineStyle::Error, msg.clone());
                                    self.batch_results.push(ToolResultItem::Text {
                                        tool: "parse_error".to_string(),
                                        target: String::new(),
                                        body: if hit_max_new {
                                            format!(
                                                "Output hit the {gen_toks}-token generation limit before closing </tool_call>. Split large writes into smaller files or incremental edit_file steps."
                                            )
                                        } else {
                                            format!("Error parsing tool_call JSON: {err}")
                                        },
                                    });
                                }
                            }
                        }
                        self.advance_tool_queue();
                    }
                }
                WorkerEvent::Info(msg) => {
                    self.push_line(LineStyle::System, msg);
                }
                WorkerEvent::Error(err) => {
                    self.generating = false;
                    self.live_thinking.clear();
                    self.live_text.clear();
                    self.push_line(LineStyle::Error, err);
                }
            }
        }

        // Poll active background shell command (runs while GPU shadow lane stays active!)
        if let Some(rc) = &self.running_cmd {
            if let Ok(res) = rc.rx.try_recv() {
                let cmd_str = rc.command.clone();
                self.running_cmd = None;
                changed = true;
                match res {
                    Ok(out) => {
                        let code_s = if out.timed_out {
                            "TIMEOUT".to_string()
                        } else {
                            out.exit_code
                                .map(|c| format!("exit {c}"))
                                .unwrap_or_else(|| "signaled".to_string())
                        };
                        let preview = single_line_preview(&out.combined_output, 110);
                        self.push_line(
                            LineStyle::ToolBody,
                            format!(
                                "╰─ {code_s} ({:.0} ms){}",
                                out.elapsed_ms,
                                if preview.is_empty() {
                                    String::new()
                                } else {
                                    format!(" · {preview}")
                                }
                            ),
                        );
                        let body = format!(
                            "[exit: {code_s}, elapsed: {:.0} ms]\n{}",
                            out.elapsed_ms, out.combined_output
                        );
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "run_command".to_string(),
                            target: cmd_str,
                            body,
                        });
                    }
                    Err(e) => {
                        self.push_line(LineStyle::Error, format!("╰─ command error: {e}"));
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "run_command".to_string(),
                            target: cmd_str,
                            body: format!("Error running command: {e}"),
                        });
                    }
                }
                // Shell command may have touched files -> rescan shadow store!
                if let Ok(mut st) = self.shadow.lock() {
                    let _ = st.scan_workspace();
                }
                self.advance_tool_queue();
            }
        }

        // Periodic background workspace rescan every 10s when idle
        if !self.is_busy() && self.last_rescan.elapsed() >= Duration::from_secs(10) {
            self.last_rescan = Instant::now();
            if let Ok(mut st) = self.shadow.lock() {
                let _ = st.scan_workspace();
            }
            changed = true;
        }

        changed
    }

    fn advance_tool_queue(&mut self) {
        if self.pending_modal.is_some() || self.running_cmd.is_some() {
            return;
        }
        while let Some(call) = self.pending_tools.pop_front() {
            let action = call.to_permission_action();
            let eval = self.policy.evaluate(&action);
            match eval {
                Err(e) => {
                    self.push_line(
                        LineStyle::Error,
                        format!("permission path error ({}): {e}", action.tool_name()),
                    );
                    self.batch_results.push(ToolResultItem::Text {
                        tool: action.tool_name().to_string(),
                        target: action.display_target(),
                        body: format!("Error: {e}"),
                    });
                }
                Ok(PermissionDecision::AutoAllow {
                    reason,
                    resolved_path,
                }) => {
                    self.push_line(
                        LineStyle::BadgeAllow,
                        format!(
                            "[AUTO-ALLOW] {} {} ({reason})",
                            action.tool_name(),
                            action.display_target()
                        ),
                    );
                    self.execute_approved_tool(call, resolved_path);
                    if self.running_cmd.is_some() {
                        return;
                    }
                }
                Ok(PermissionDecision::SessionAllow {
                    reason,
                    resolved_path,
                }) => {
                    self.push_line(
                        LineStyle::BadgeSession,
                        format!(
                            "[SESSION-ALLOW] {} {} ({reason})",
                            action.tool_name(),
                            action.display_target()
                        ),
                    );
                    self.execute_approved_tool(call, resolved_path);
                    if self.running_cmd.is_some() {
                        return;
                    }
                }
                Ok(PermissionDecision::RequirePrompt {
                    reason,
                    detail,
                    session_key,
                    resolved_path,
                }) => {
                    self.pending_modal = Some(PendingPermission {
                        call,
                        reason,
                        detail,
                        session_key,
                        resolved_path,
                        for_slash_mount: false,
                    });
                    return;
                }
            }
        }

        // All tool calls in batch finished -> hand batch back to GPU worker!
        if !self.batch_results.is_empty() {
            let items = std::mem::take(&mut self.batch_results);
            self.generating = true;
            self.worker.send_fg(WorkerCmd::ToolResultsBatch { items });
        }
    }

    fn resolve_modal(&mut self, allow: bool, allow_session: bool) {
        let Some(modal) = self.pending_modal.take() else {
            return;
        };
        let tool_name = modal.call.tool_name();
        let target = modal.call.to_permission_action().display_target();

        if allow {
            if allow_session {
                self.policy.grant_session(modal.session_key);
                self.push_line(
                    LineStyle::BadgeSession,
                    format!("[ALLOW-SESSION] {tool_name} {target}"),
                );
            } else {
                self.push_line(
                    LineStyle::BadgeSession,
                    format!("[ALLOW-ONCE] {tool_name} {target}"),
                );
            }
            if modal.for_slash_mount {
                if let Some(canon) = modal.resolved_path {
                    self.dispatch_slash_mount(canon);
                }
            } else {
                self.execute_approved_tool(modal.call, modal.resolved_path);
                self.advance_tool_queue();
            }
        } else {
            self.push_line(
                LineStyle::BadgeDeny,
                format!("[DENIED] {tool_name} {target}"),
            );
            if !modal.for_slash_mount {
                self.batch_results.push(ToolResultItem::Text {
                    tool: tool_name.to_string(),
                    target,
                    body: "Permission denied by user.".to_string(),
                });
                self.advance_tool_queue();
            }
        }
    }

    fn execute_approved_tool(&mut self, call: ParsedToolCall, resolved_path: Option<PathBuf>) {
        let workdir = self.policy.workdir().to_path_buf();
        match call {
            ParsedToolCall::ListFiles { path, max_depth } => {
                self.push_line(LineStyle::ToolHeader, format!("╭─ list_files · {path}"));
                let target = resolved_path.unwrap_or_else(|| workdir.clone());
                match exec_list_files(&target, &workdir, max_depth) {
                    Ok(out) => {
                        let summary = if out.trim() == "(empty directory)" {
                            "╰─ ✓ (empty)".to_string()
                        } else {
                            format!("╰─ ✓ {} entries", out.lines().count())
                        };
                        self.push_line(LineStyle::ToolBody, summary);
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "list_files".to_string(),
                            target: path,
                            body: out,
                        });
                    }
                    Err(e) => {
                        self.push_line(LineStyle::Error, format!("╰─ ✕ {e}"));
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "list_files".to_string(),
                            target: path,
                            body: format!("Error: {e}"),
                        });
                    }
                }
            }
            ParsedToolCall::SearchFiles { path, pattern } => {
                self.push_line(
                    LineStyle::ToolHeader,
                    format!("╭─ search_files · '{pattern}' in {path}"),
                );
                let target = resolved_path.unwrap_or_else(|| workdir.clone());
                match exec_search_files(&target, &workdir, &pattern) {
                    Ok(out) => {
                        let count = out.lines().count();
                        self.push_line(LineStyle::ToolBody, format!("╰─ ✓ {count} lines"));
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "search_files".to_string(),
                            target: format!("{path}:{pattern}"),
                            body: out,
                        });
                    }
                    Err(e) => {
                        self.push_line(LineStyle::Error, format!("╰─ ✕ {e}"));
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "search_files".to_string(),
                            target: path,
                            body: format!("Error: {e}"),
                        });
                    }
                }
            }
            ParsedToolCall::ReadFile {
                path,
                start_line,
                end_line,
            } => {
                self.push_line(LineStyle::ToolHeader, format!("╭─ read_file · {path}"));
                let canon = resolved_path.unwrap_or_else(|| workdir.join(&path));
                let rel_opt = self.policy.rel_to_workdir(&canon);

                // Live `.ikv` mount HIT path for whole-file workspace reads!
                if start_line.is_none() && end_line.is_none() {
                    if let Some(rel) = &rel_opt {
                        let fresh = self
                            .shadow
                            .lock()
                            .ok()
                            .and_then(|mut s| s.fresh_ikv_for(rel));
                        if let Some((ikv_path, toks, _bytes)) = fresh {
                            if self.telemetry.naive_tok() + toks + 256 < self.telemetry.max_ctx {
                                self.push_line(
                                    LineStyle::ToolBody,
                                    format!("╰─ stitching cached .ikv ({toks} tok)..."),
                                );
                                self.batch_results.push(ToolResultItem::MountIkv {
                                    tool: "read_file".to_string(),
                                    rel_path: rel.clone(),
                                    ikv_path,
                                });
                                return;
                            }
                        }
                    }
                }

                // Fallback: raw text read + bump priority in ShadowStore for background compilation!
                match exec_read_file_text(&canon, start_line, end_line) {
                    Ok(text) => {
                        let lines = text.lines().count();
                        let bytes = text.len();
                        let suffix = if let Some(rel) = &rel_opt {
                            if let Ok(mut s) = self.shadow.lock() {
                                s.bump_priority(rel);
                            }
                            " (queued for .shadow-ikv)"
                        } else {
                            ""
                        };
                        self.push_line(
                            LineStyle::ToolBody,
                            format!(
                                "╰─ ✓ {lines} lines ({}){suffix}",
                                fmt_bytes_compact(bytes as u64)
                            ),
                        );
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "read_file".to_string(),
                            target: path,
                            body: text,
                        });
                    }
                    Err(e) => {
                        self.push_line(LineStyle::Error, format!("╰─ ✕ {e}"));
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "read_file".to_string(),
                            target: path,
                            body: format!("Error: {e}"),
                        });
                    }
                }
            }
            ParsedToolCall::EditFile {
                path,
                old_str,
                new_str,
                replace_all,
            } => {
                self.push_line(LineStyle::ToolHeader, format!("╭─ edit_file · {path}"));
                let canon = resolved_path.unwrap_or_else(|| workdir.join(&path));
                let prev_contents = read_previous_contents(&canon);
                match exec_edit_file(&canon, &old_str, &new_str, replace_all) {
                    Ok(sum) => {
                        let new_contents = std::fs::read_to_string(&canon).unwrap_or_default();
                        let rel = self.policy.rel_to_workdir(&canon).unwrap_or_else(|| canon.to_string_lossy().replace('\\', "/"));
                        self.undo.push(UndoEntry {
                            canonical_path: canon.clone(),
                            rel_display: rel,
                            tool_name: "edit_file".to_string(),
                            previous: prev_contents,
                            new_contents: new_contents,
                        });
                        if let Some(rel) = self.policy.rel_to_workdir(&canon) {
                            if let Ok(mut s) = self.shadow.lock() {
                                let _ = s.mark_modified_and_prioritize(&rel);
                            }
                        }
                        self.push_line(
                            LineStyle::ToolBody,
                            format!(
                                "╰─ ✓ {} match{} (+{}/-{} lines · marked stale & prioritized)",
                                sum.replacements,
                                if sum.replacements == 1 { "" } else { "es" },
                                sum.added_lines,
                                sum.removed_lines
                            ),
                        );
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "edit_file".to_string(),
                            target: path,
                            body: format!(
                                "Replaced {} occurrence(s) (+{}/-{} lines, {} bytes).",
                                sum.replacements, sum.added_lines, sum.removed_lines, sum.new_bytes
                            ),
                        });
                    }
                    Err(e) => {
                        self.push_line(LineStyle::Error, format!("╰─ ✕ {e}"));
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "edit_file".to_string(),
                            target: path,
                            body: format!("Error: {e}"),
                        });
                    }
                }
            }
            ParsedToolCall::WriteFile { path, content } => {
                self.push_line(LineStyle::ToolHeader, format!("╭─ write_file · {path}"));
                let canon = resolved_path.unwrap_or_else(|| workdir.join(&path));
                let prev_contents = read_previous_contents(&canon);
                match exec_write_file(&canon, &content) {
                    Ok(msg) => {
                        let new_contents = std::fs::read_to_string(&canon).unwrap_or_default();
                        let rel = self.policy.rel_to_workdir(&canon).unwrap_or_else(|| canon.to_string_lossy().replace('\\', "/"));
                        self.undo.push(UndoEntry {
                            canonical_path: canon.clone(),
                            rel_display: rel,
                            tool_name: "write_file".to_string(),
                            previous: prev_contents,
                            new_contents: new_contents,
                        });
                        if let Some(rel) = self.policy.rel_to_workdir(&canon) {
                            if let Ok(mut s) = self.shadow.lock() {
                                let _ = s.mark_modified_and_prioritize(&rel);
                            }
                        }
                        self.push_line(
                            LineStyle::ToolBody,
                            format!("╰─ ✓ {msg} (queued for .shadow-ikv)"),
                        );
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "write_file".to_string(),
                            target: path,
                            body: msg,
                        });
                    }
                    Err(e) => {
                        self.push_line(LineStyle::Error, format!("╰─ ✕ {e}"));
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "write_file".to_string(),
                            target: path,
                            body: format!("Error: {e}"),
                        });
                    }
                }
            }
            ParsedToolCall::DeleteFile { path } => {
                self.push_line(LineStyle::ToolHeader, format!("╭─ delete_file · {path}"));
                let canon = resolved_path.unwrap_or_else(|| workdir.join(&path));
                match exec_delete_file(&canon) {
                    Ok(msg) => {
                        if let Some(rel) = self.policy.rel_to_workdir(&canon) {
                            if let Ok(mut s) = self.shadow.lock() {
                                let _ = s.mark_deleted(&rel);
                            }
                        }
                        self.push_line(LineStyle::ToolBody, format!("╰─ ✓ {msg}"));
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "delete_file".to_string(),
                            target: path,
                            body: msg,
                        });
                    }
                    Err(e) => {
                        self.push_line(LineStyle::Error, format!("╰─ ✕ {e}"));
                        self.batch_results.push(ToolResultItem::Text {
                            tool: "delete_file".to_string(),
                            target: path,
                            body: format!("Error: {e}"),
                        });
                    }
                }
            }
            ParsedToolCall::RunCommand { command } => {
                self.push_line(LineStyle::ToolHeader, format!("╭─ run_command · {command}"));
                // Execute on a background thread so TUI stays 60fps AND GPU shadow compiler runs!
                let (tx, rx) = mpsc::channel();
                let cmd_clone = command.clone();
                let wd_clone = workdir;
                std::thread::spawn(move || {
                    let res = exec_run_command(&wd_clone, &cmd_clone, CMD_TIMEOUT_SECS);
                    let _ = tx.send(res);
                });
                self.running_cmd = Some(RunningCommand {
                    command,
                    rx,
                    started: Instant::now(),
                });
            }
        }
    }

    fn dispatch_slash_mount(&mut self, canon: PathBuf) {
        let rel = self
            .policy
            .rel_to_workdir(&canon)
            .unwrap_or_else(|| canon.to_string_lossy().to_string());
        let fresh = self
            .shadow
            .lock()
            .ok()
            .and_then(|mut s| s.fresh_ikv_for(&rel))
            .map(|(p, _, _)| p);
        self.worker.send_fg(WorkerCmd::MountFile {
            rel_path: rel,
            abs_path: canon,
            ikv_path: fresh,
        });
    }

    fn submit_input(&mut self, raw: String) {
        let line = raw.trim().to_string();
        if line.is_empty() {
            return;
        }
        if self.history.last().map(|s| s.as_str()) != Some(line.as_str()) {
            self.history.push(line.clone());
        }
        self.history_idx = None;
        self.scroll_offset = 0;

        if line.starts_with('/') {
            self.handle_slash_command(&line);
            return;
        }

        if self.is_busy() {
            self.push_line(
                LineStyle::Error,
                "agent is busy; wait for completion or press Ctrl+C to stop generation",
            );
            return;
        }

        self.push_line(LineStyle::User, &line);
        self.tool_turns_this_prompt = 0;
        self.generating = true;
        self.worker.send_fg(WorkerCmd::UserMessage { text: line });
    }

    fn handle_slash_command(&mut self, line: &str) {
        let mut parts = line.splitn(2, char::is_whitespace);
        let cmd = parts.next().unwrap_or("");
        let arg = parts.next().unwrap_or("").trim();

        match cmd {
            "/help" => {
                let policy_str = if self.policy.strict_edits_only() {
                    "STRICT (--strict-edits-only ON): in-workdir edits auto-allowed; reads/shells/deletes/.git/.shadow-ikv/escapes prompt"
                } else {
                    "DEFAULT: in-workdir edits & reads auto-allowed; shells/deletes/.git/.shadow-ikv/escapes ALWAYS prompt"
                };
                for l in [
                    "Commands:",
                    "  /help          show this help & permission policy",
                    "  /tokens        show detailed Dual Token Telemetry (naive vs computed, SWA/Global/48L, Kv256k-Sparse, RAM)",
                    "  /shadow        rescan workspace & list .shadow-ikv/ file status",
                    "  /mount <path>  mount a file's .ikv directly into live KV context (compiles if needed)",
                    "  /pack-now      prioritize & pack all pending/stale workspace files into .shadow-ikv/",
                    "  /strict        toggle --strict-edits-only permission mode",
                    "  /effort <f>    set thinking effort level (0.0 .. 1.0)",
                    "  /transcript    show path to auto-saved session transcript markdown",
                    "  /diff          show a readable diff of the most recent edit/write",
                    "  /undo          undo the most recent edit/write",
                    "  /clear         reset conversation context & transcript",
                    "  /quit          exit harness cleanly",
                    "Keys: PgUp/PgDn or Alt+Up/Down scroll · Up/Down history · Ctrl+C stop/quit",
                    &format!("Policy: {policy_str}"),
                ] {
                    self.push_line(LineStyle::System, l);
                }
            }
            "/transcript" => {
                if let Some(rec) = &self.recorder {
                    self.push_line(
                        LineStyle::System,
                        format!("live transcript: {}", rec.path.display()),
                    );
                } else {
                    self.push_line(LineStyle::Error, "transcript recorder unavailable");
                }
            }
            "/tokens" => {
                for l in self.telemetry.format_detailed_report() {
                    self.push_line(LineStyle::System, l);
                }
            }
            "/shadow" => {
                let res = self.shadow.lock().ok().map(|mut s| {
                    let _ = s.scan_workspace();
                    (s.stats(), s.entries_snapshot(), s.queue_snapshot())
                });
                if let Some((st, entries, queue)) = res {
                    self.push_line(
                        LineStyle::System,
                        format!(
                            "Shadow .ikv: {}/{} fresh | {} stale | {} queued ({} in queue) | {} errors | {} on disk",
                            st.fresh,
                            st.total,
                            st.stale,
                            st.queued,
                            queue.len(),
                            st.errors,
                            fmt_bytes_compact(st.total_ikv_bytes)
                        ),
                    );
                    for e in entries.iter().take(40) {
                        let status_s = match &e.status {
                            ShadowState::Fresh => format!(
                                "fresh  {:>6} tok  {:>8}",
                                e.tokens,
                                fmt_bytes_compact(e.disk_bytes)
                            ),
                            ShadowState::Compiling {
                                done_tok,
                                total_tok,
                            } => {
                                let pct = if *total_tok == 0 {
                                    0
                                } else {
                                    (done_tok * 100 / total_tok).min(100)
                                };
                                format!("packing {pct:>3}% ({done_tok}/{total_tok} tok)")
                            }
                            ShadowState::Stale => "stale  (re-queued)".to_string(),
                            ShadowState::Queued => "queued".to_string(),
                            ShadowState::Error(m) => format!("error: {m}"),
                        };
                        self.push_line(
                            LineStyle::ToolBody,
                            format!("  {} {:<36} {status_s}", e.status.glyph(), e.rel_path),
                        );
                    }
                    if entries.len() > 40 {
                        self.push_line(
                            LineStyle::System,
                            format!("  ... and {} more files", entries.len() - 40),
                        );
                    }
                }
            }
            "/mount" => {
                if arg.is_empty() {
                    self.push_line(LineStyle::Error, "usage: /mount <path>");
                    return;
                }
                let call = ParsedToolCall::ReadFile {
                    path: arg.to_string(),
                    start_line: None,
                    end_line: None,
                };
                match self.policy.evaluate(&call.to_permission_action()) {
                    Err(e) => self.push_line(LineStyle::Error, format!("/mount error: {e}")),
                    Ok(PermissionDecision::AutoAllow { resolved_path, .. })
                    | Ok(PermissionDecision::SessionAllow { resolved_path, .. }) => {
                        if let Some(canon) = resolved_path {
                            self.dispatch_slash_mount(canon);
                        }
                    }
                    Ok(PermissionDecision::RequirePrompt {
                        reason,
                        detail,
                        session_key,
                        resolved_path,
                    }) => {
                        self.pending_modal = Some(PendingPermission {
                            call,
                            reason,
                            detail,
                            session_key,
                            resolved_path,
                            for_slash_mount: true,
                        });
                    }
                }
            }
            "/pack-now" => {
                self.worker.send_bg_hint(WorkerCmd::PackNow);
            }
            "/strict" => {
                let on = self.policy.toggle_strict();
                self.push_line(
                    LineStyle::System,
                    if on {
                        "STRICT mode ON: read_file/list_files/search_files now require approval (in-workdir edits remain auto-allowed)"
                    } else {
                        "STRICT mode OFF: in-workdir reads & edits auto-allowed (shells, deletes, .git/.shadow-ikv & escapes still prompt)"
                    },
                );
            }
            "/effort" => {
                if arg.is_empty() {
                    self.push_line(
                        LineStyle::System,
                        format!("current thinking effort: {:.2} (usage: /effort 0.0..1.0)", self.effort),
                    );
                    return;
                }
                match arg.parse::<f32>() {
                    Ok(v) if v.is_finite() => {
                        self.effort = v.clamp(0.0, 1.0);
                        self.worker.send_fg(WorkerCmd::SetEffort(self.effort));
                    }
                    _ => {
                        self.push_line(LineStyle::Error, "usage: /effort <0.0..1.0>");
                    }
                }
            }
            "/diff" => {
                match self.undo.peek() {
                    Some(entry) => {
                        let diff = format_diff(entry);
                        for line in diff.lines() {
                            self.push_line(LineStyle::System, line);
                        }
                    }
                    None => {
                        self.push_line(LineStyle::System, "No recorded edits/writes to diff yet.");
                    }
                }
            }
            "/undo" => {
                match self.undo.pop() {
                    Some(entry) => {
                        match undo_entry_apply(&entry) {
                            Ok(()) => {
                                let rel = entry.rel_display.clone();
                                if let Ok(mut st) = self.shadow.lock() {
                                    if entry.previous.is_none() {
                                        let _ = st.mark_deleted(&rel);
                                    } else {
                                        let _ = st.mark_modified_and_prioritize(&rel);
                                    }
                                }
                                let restored = if entry.previous.is_none() {
                                    "removed newly created file".to_string()
                                } else {
                                    "restored previous contents".to_string()
                                };
                                self.push_line(
                                    LineStyle::System,
                                    format!("undo {} on {}: {restored}", entry.tool_name, rel),
                                );
                            }
                            Err(e) => {
                                self.undo.push(entry.clone());
                                self.push_line(LineStyle::Error, format!("undo failed: {e}"));
                            }
                        }
                    }
                    None => {
                        self.push_line(LineStyle::System, "Nothing to undo (undo stack empty).");
                    }
                }
            }
            "/clear" => {
                self.transcript.clear();
                self.mounted_files.clear();
                self.scroll_offset = 0;
                self.pending_tools.clear();
                self.batch_results.clear();
                self.pending_modal = None;
                self.undo.clear();
                self.worker.send_fg(WorkerCmd::ClearSession);
            }
            "/quit" | "/exit" => {
                self.should_quit = true;
            }
            other => {
                self.push_line(
                    LineStyle::Error,
                    format!("unknown command '{other}' (type /help)"),
                );
            }
        }
    }

    // -------------------------------------------------------------------------
    // Line Editor Operations
    // -------------------------------------------------------------------------

    fn char_to_byte_idx(&self, char_idx: usize) -> usize {
        self.input
            .char_indices()
            .nth(char_idx)
            .map(|(b, _)| b)
            .unwrap_or(self.input.len())
    }

    fn input_char_len(&self) -> usize {
        self.input.chars().count()
    }

    fn insert_char(&mut self, ch: char) {
        let byte_idx = self.char_to_byte_idx(self.cursor_char);
        self.input.insert(byte_idx, ch);
        self.cursor_char += 1;
    }

    fn backspace(&mut self) {
        if self.cursor_char == 0 {
            return;
        }
        let end = self.char_to_byte_idx(self.cursor_char);
        let start = self.char_to_byte_idx(self.cursor_char - 1);
        self.input.drain(start..end);
        self.cursor_char -= 1;
    }

    fn delete_at_cursor(&mut self) {
        if self.cursor_char >= self.input_char_len() {
            return;
        }
        let start = self.char_to_byte_idx(self.cursor_char);
        let end = self.char_to_byte_idx(self.cursor_char + 1);
        self.input.drain(start..end);
    }

    fn delete_word_back(&mut self) {
        if self.cursor_char == 0 {
            return;
        }
        let chars: Vec<char> = self.input.chars().collect();
        let mut idx = self.cursor_char;
        while idx > 0 && chars[idx - 1].is_whitespace() {
            idx -= 1;
        }
        while idx > 0 && !chars[idx - 1].is_whitespace() {
            idx -= 1;
        }
        let start = self.char_to_byte_idx(idx);
        let end = self.char_to_byte_idx(self.cursor_char);
        self.input.drain(start..end);
        self.cursor_char = idx;
    }

    fn history_prev(&mut self) {
        if self.history.is_empty() {
            return;
        }
        let next_idx = match self.history_idx {
            None => self.history.len() - 1,
            Some(0) => 0,
            Some(i) => i - 1,
        };
        self.history_idx = Some(next_idx);
        self.input = self.history[next_idx].clone();
        self.cursor_char = self.input_char_len();
    }

    fn history_next(&mut self) {
        let Some(cur) = self.history_idx else {
            return;
        };
        if cur + 1 >= self.history.len() {
            self.history_idx = None;
            self.input.clear();
            self.cursor_char = 0;
        } else {
            let next_idx = cur + 1;
            self.history_idx = Some(next_idx);
            self.input = self.history[next_idx].clone();
            self.cursor_char = self.input_char_len();
        }
    }
}

// =============================================================================
// Split-Pane ANSI Renderer
// =============================================================================

fn single_line_preview(s: &str, max_chars: usize) -> String {
    let clean: String = s
        .chars()
        .map(|c| if matches!(c, '\n' | '\r' | '\t') { ' ' } else { c })
        .collect();
    let collapsed = clean.split_whitespace().collect::<Vec<_>>().join(" ");
    truncate_chars(&collapsed, max_chars)
}

fn char_width(ch: char) -> usize {
    match ch {
        // Common emoji / wide symbols we emit in badges
        '\u{26A1}' | '\u{1F300}'..='\u{1FAFF}' => 2,
        c if c.is_control() => 0,
        _ => 1,
    }
}

fn display_width(s: &str) -> usize {
    let mut w = 0usize;
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for nc in chars.by_ref() {
                if ('@'..='~').contains(&nc) {
                    break;
                }
            }
            continue;
        }
        w += char_width(c);
    }
    w
}

fn truncate_chars(s: &str, max_cols: usize) -> String {
    if max_cols == 0 {
        return String::new();
    }
    let mut out = String::new();
    let mut cols = 0usize;
    for ch in s.chars() {
        let cw = char_width(ch);
        if cols + cw > max_cols {
            if max_cols >= 3 && cols <= max_cols.saturating_sub(1) {
                out.push('…');
            }
            break;
        }
        out.push(ch);
        cols += cw;
    }
    out
}

fn pad_plain(s: &str, width: usize) -> String {
    let clipped = truncate_chars(s, width);
    let w = display_width(&clipped);
    if w < width {
        format!("{clipped}{}", " ".repeat(width - w))
    } else {
        clipped
    }
}

fn wrap_plain(text: &str, width: usize) -> Vec<String> {
    let width = width.max(8);
    if text.is_empty() {
        return vec![String::new()];
    }
    let mut lines = Vec::new();
    let mut cur = String::new();
    let mut cur_w = 0usize;
    for ch in text.chars() {
        let cw = char_width(ch);
        if cur_w + cw > width && !cur.is_empty() {
            lines.push(std::mem::take(&mut cur));
            cur_w = 0;
        }
        cur.push(ch);
        cur_w += cw;
    }
    if !cur.is_empty() || lines.is_empty() {
        lines.push(cur);
    }
    lines
}

fn style_ansi(style: &LineStyle) -> &'static str {
    match style {
        LineStyle::User => "\x1b[1;96m",
        LineStyle::Assistant => "\x1b[97m",
        LineStyle::Thinking => "\x1b[2;3m",
        LineStyle::System => "\x1b[38;5;245m",
        LineStyle::Error => "\x1b[1;91m",
        LineStyle::ToolHeader => "\x1b[94m",
        LineStyle::ToolBody => "\x1b[38;5;250m",
        LineStyle::BadgeAllow => "\x1b[92m",
        LineStyle::BadgeSession => "\x1b[96m",
        LineStyle::BadgeDeny => "\x1b[91m",
        LineStyle::IkvHit => "\x1b[1;93m",
    }
}

fn shadow_status_label(st: &ShadowWorkerStatus, fresh: usize, total: usize) -> String {
    match st {
        ShadowWorkerStatus::Disabled => "Shadow: OFF".to_string(),
        ShadowWorkerStatus::Idle => format!("Shadow: {fresh}/{total} .ikv · IDLE"),
        ShadowWorkerStatus::PausedGpuActive => {
            format!("Shadow: {fresh}/{total} .ikv · PAUSED (GPU active)")
        }
        ShadowWorkerStatus::PausedCtxCap { fg_pos } => format!(
            "Shadow: {fresh}/{total} .ikv · PAUSED (ctx {} > cap)",
            fmt_tok_compact(*fg_pos)
        ),
        ShadowWorkerStatus::Packing {
            rel_path,
            done_tok,
            total_tok,
        } => {
            let pct = if *total_tok == 0 {
                0
            } else {
                (done_tok * 100 / total_tok).min(100)
            };
            let short = rel_path.rsplit('/').next().unwrap_or(rel_path);
            format!("PACKING {short} {pct}% ({fresh}/{total})")
        }
    }
}

fn render_frame(app: &mut AgentApp) {
    let (w, h) = term_size();
    let split = w >= 100;
    let sidebar_w = if split { (w / 3).clamp(32, 40) } else { 0 };
    let main_w = if split { w - sidebar_w - 1 } else { w };

    // Layout rows (1-indexed):
    // Row 1: Header Bar 1 (brand, workdir, model/ctx, shadow status, strict badge)
    // Row 2: Header Bar 2 (Dual Token Telemetry status line)
    // Rows 3 .. body_end: Main Transcript (+ Right Sidebar when split)
    // If !split: Row h-2 is compact Shadow bottom bar
    // Row h-1: Horizontal divider / activity status
    // Row h  : Input prompt
    let body_top = 3usize;
    let footer_rows = if split { 2usize } else { 3usize };
    let body_h = h.saturating_sub(2 + footer_rows).max(4);

    let (shadow_stats, shadow_entries) = app
        .shadow
        .lock()
        .map(|s| (s.stats(), s.entries_snapshot()))
        .unwrap_or_default();

    let mut frame = String::with_capacity(w * h * 2);
    frame.push_str("\x1b[?25l");

    // -------------------------------------------------------------------------
    // Row 1: Primary Header Bar
    // -------------------------------------------------------------------------
    let shadow_lbl = shadow_status_label(&app.shadow_status, shadow_stats.fresh, shadow_stats.total);
    let mode_badge = if app.policy.strict_edits_only() {
        "[STRICT]"
    } else {
        "[AUTO-EDIT]"
    };
    let header1_plain = format!(
        " inkling-ikv │ {} │ {} │ {} │ {} │ {}",
        app.workdir_name,
        app.model_short,
        app.kv_mode_label,
        shadow_lbl,
        mode_badge
    );
    frame.push_str("\x1b[1;1H\x1b[48;5;236m\x1b[1;97m");
    frame.push_str(&pad_plain(&header1_plain, w));
    frame.push_str("\x1b[0m");

    // -------------------------------------------------------------------------
    // Row 2: Live Dual Token Telemetry Bar
    // -------------------------------------------------------------------------
    let header2_plain = format!(" {}", app.telemetry.format_status_bar());
    frame.push_str("\x1b[2;1H\x1b[48;5;234m\x1b[38;5;159m");
    frame.push_str(&pad_plain(&header2_plain, w));
    frame.push_str("\x1b[0m");

    // -------------------------------------------------------------------------
    // Build Wrapped Main Transcript Lines (including live streaming buffers)
    // -------------------------------------------------------------------------
    let mut rendered: Vec<(LineStyle, String)> = Vec::new();
    let text_w = main_w.saturating_sub(2).max(10);
    for entry in &app.transcript {
        let prefix = match entry.style {
            LineStyle::User => "› ",
            _ => "  ",
        };
        let wrapped = wrap_plain(&entry.text, text_w);
        for (i, wl) in wrapped.into_iter().enumerate() {
            let lead = if i == 0 { prefix } else { "  " };
            rendered.push((entry.style.clone(), format!("{lead}{wl}")));
        }
    }
    if app.generating {
        if !app.live_thinking.is_empty() {
            let preview = single_line_preview(&app.live_thinking, text_w.saturating_sub(18));
            rendered.push((
                LineStyle::Thinking,
                format!("  thinking ({} ch): {preview}", app.live_thinking.len()),
            ));
        }
        if !app.live_text.is_empty() {
            for raw_l in app.live_text.split('\n') {
                for wl in wrap_plain(raw_l, text_w) {
                    rendered.push((LineStyle::Assistant, format!("  {wl}")));
                }
            }
        } else if app.live_thinking.is_empty() {
            rendered.push((LineStyle::System, "  ... generating ...".to_string()));
        }
    }
    if let Some(rc) = &app.running_cmd {
        let secs = rc.started.elapsed().as_secs_f64();
        rendered.push((
            LineStyle::System,
            format!("  running `{}` ({secs:.1}s) · GPU shadow lane active", rc.command),
        ));
    }

    let total_lines = rendered.len();
    let max_scroll = total_lines.saturating_sub(body_h);
    if app.scroll_offset > max_scroll {
        app.scroll_offset = max_scroll;
    }
    let end_idx = total_lines.saturating_sub(app.scroll_offset);
    let start_idx = end_idx.saturating_sub(body_h);

    // -------------------------------------------------------------------------
    // Build Right Sidebar Lines (when split)
    // -------------------------------------------------------------------------
    let sidebar_lines: Vec<(&'static str, String)> = if split {
        build_sidebar_lines(app, &shadow_stats, &shadow_entries, sidebar_w, body_h)
    } else {
        Vec::new()
    };

    // -------------------------------------------------------------------------
    // Render Body Rows
    // -------------------------------------------------------------------------
    for row_i in 0..body_h {
        let term_row = body_top + row_i;
        frame.push_str(&format!("\x1b[{term_row};1H"));
        if let Some((style, line)) = rendered.get(start_idx + row_i) {
            frame.push_str(style_ansi(style));
            frame.push_str(&pad_plain(line, main_w));
            frame.push_str("\x1b[0m");
        } else {
            frame.push_str(&" ".repeat(main_w));
        }

        if split {
            frame.push_str("\x1b[38;5;239m│\x1b[0m");
            if let Some((ansi, sline)) = sidebar_lines.get(row_i) {
                frame.push_str(ansi);
                frame.push_str(&pad_plain(sline, sidebar_w));
                frame.push_str("\x1b[0m");
            } else {
                frame.push_str(&" ".repeat(sidebar_w));
            }
        }
    }

    // -------------------------------------------------------------------------
    // Compact Shadow Bar (narrow terminal fallback when width < 100)
    // -------------------------------------------------------------------------
    if !split {
        let row = body_top + body_h;
        let mounted_n = app.mounted_files.len();
        let compact = format!(
            " {shadow_lbl} │ Mounted: {mounted_n} file{} │ Disk: {}",
            if mounted_n == 1 { "" } else { "s" },
            fmt_bytes_compact(shadow_stats.total_ikv_bytes)
        );
        frame.push_str(&format!("\x1b[{row};1H\x1b[48;5;235m\x1b[38;5;250m"));
        frame.push_str(&pad_plain(&compact, w));
        frame.push_str("\x1b[0m");
    }

    // -------------------------------------------------------------------------
    // Divider Row (h - 1)
    // -------------------------------------------------------------------------
    let div_row = h - 1;
    let hint = if app.pending_modal.is_some() {
        " PERMISSION MODAL: [Y] Allow once · [A] Allow session · [N] Deny "
    } else if app.generating {
        " Generating... · Ctrl+C stop generation · PgUp/Dn scroll "
    } else if app.scroll_offset > 0 {
        " SCROLLED UP · PgUp/PgDn or Alt+Up/Down scroll · Enter sends prompt "
    } else {
        " /help · /tokens · /shadow · /mount <file> · /pack-now · /strict · /clear · Ctrl+C quit "
    };
    let div_w = w.saturating_sub(display_width(hint));
    let left_dash = "─".repeat(2.min(div_w));
    let right_dash = "─".repeat(div_w.saturating_sub(2));
    frame.push_str(&format!(
        "\x1b[{div_row};1H\x1b[38;5;240m{left_dash}\x1b[38;5;248m{hint}\x1b[38;5;240m{right_dash}\x1b[0m"
    ));

    // -------------------------------------------------------------------------
    // Input Prompt Row (h)
    // -------------------------------------------------------------------------
    let prompt_prefix = "❯ ";
    let max_input_w = w.saturating_sub(3).max(8);
    let chars: Vec<char> = app.input.chars().collect();
    let scroll_x = if app.cursor_char >= max_input_w {
        app.cursor_char - max_input_w + 1
    } else {
        0
    };
    let visible_input: String = chars.iter().skip(scroll_x).take(max_input_w).collect();
    frame.push_str(&format!("\x1b[{h};1H\x1b[1;96m{prompt_prefix}\x1b[0m"));
    frame.push_str(&pad_plain(&visible_input, w.saturating_sub(2)));

    // -------------------------------------------------------------------------
    // Centered Permission Modal Overlay (when awaiting approval!)
    // -------------------------------------------------------------------------
    if let Some(modal) = &app.pending_modal {
        draw_permission_modal(&mut frame, modal, w, h);
    }

    // Position visible cursor at input prompt (hide when modal is open)
    if app.pending_modal.is_none() {
        let cur_col = 3 + app.cursor_char.saturating_sub(scroll_x);
        frame.push_str(&format!("\x1b[{h};{cur_col}H\x1b[?25h"));
    }

    let mut out = io::stdout();
    let _ = out.write_all(frame.as_bytes());
    let _ = out.flush();
}

fn build_sidebar_lines(
    app: &AgentApp,
    stats: &crate::harness::shadow::ShadowStats,
    entries: &[ShadowEntry],
    sidebar_w: usize,
    body_h: usize,
) -> Vec<(&'static str, String)> {
    let mut lines: Vec<(&'static str, String)> = Vec::with_capacity(body_h);
    let t = &app.telemetry;

    // Section 1: Dual Token Telemetry Breakdown
    lines.push(("\x1b[1;96m", " TOKEN TELEMETRY".to_string()));
    lines.push((
        "\x1b[97m",
        format!(
            "  Naive    : {} / {}",
            fmt_tok_compact(t.naive_tok()),
            fmt_tok_compact(t.max_ctx)
        ),
    ));
    lines.push((
        "\x1b[92m",
        format!(
            "  Computed : {} ({:.1}% skip)",
            fmt_tok_compact(t.prefilled_tok()),
            t.skipped_pct()
        ),
    ));
    lines.push((
        "\x1b[38;5;250m",
        format!(
            "  Attn 48L : SWA {} / G {}",
            fmt_tok_compact(t.attn_swa_tok()),
            fmt_tok_compact(t.attn_global_tok())
        ),
    ));
    lines.push((
        "\x1b[38;5;250m",
        format!(
            "  48L avg  : {} · Sp {}",
            fmt_tok_compact(t.attn_48l_avg().round() as usize),
            fmt_tok_compact(t.sparse_equiv_tok())
        ),
    ));
    lines.push((
        "\x1b[38;5;245m",
        format!(
            "  RAM eq   : {:.1}M .ikv / {:.1}M f16",
            t.ikv_equiv_kib() / 1024.0,
            t.fp16_full_kv_kib() / 1024.0
        ),
    ));

    // Section 2: Mounted Files in Live Context
    lines.push(("\x1b[38;5;239m", "─".repeat(sidebar_w)));
    lines.push((
        "\x1b[1;93m",
        format!(" MOUNTED IN CTX ({})", app.mounted_files.len()),
    ));
    if app.mounted_files.is_empty() {
        lines.push(("\x1b[38;5;244m", "  (none — use /mount or read)".to_string()));
    } else {
        for m in app.mounted_files.iter().rev().take(4) {
            let meta = format!("{} {:.0}ms", fmt_tok_compact(m.tokens), m.stitch_ms);
            let name_w = sidebar_w.saturating_sub(meta.len() + 7).max(6);
            let short = truncate_chars(&m.rel_path, name_w);
            lines.push(("\x1b[93m", format!("  ⚡ {short} ({meta})")));
        }
    }

    // Section 3: Shadow .ikv Directory List
    lines.push(("\x1b[38;5;239m", "─".repeat(sidebar_w)));
    lines.push((
        "\x1b[1;94m",
        format!(
            " SHADOW .IKV ({}/{} · {})",
            stats.fresh,
            stats.total,
            fmt_bytes_compact(stats.total_ikv_bytes)
        ),
    ));

    // Prioritize Compiling, Stale, Fresh, Queued, Error for sidebar visibility
    let mut sorted: Vec<&ShadowEntry> = entries.iter().collect();
    sorted.sort_by_key(|e| {
        let rank = match e.status {
            ShadowState::Compiling { .. } => 0,
            ShadowState::Stale => 1,
            ShadowState::Fresh => 2,
            ShadowState::Queued => 3,
            ShadowState::Error(_) => 4,
        };
        (rank, e.rel_path.as_str())
    });

    let avail = body_h.saturating_sub(lines.len());
    for e in sorted.into_iter().take(avail) {
        let (ansi, tag) = match &e.status {
            ShadowState::Fresh => ("\x1b[92m", fmt_tok_compact(e.tokens)),
            ShadowState::Compiling {
                done_tok,
                total_tok,
            } => {
                let pct = if *total_tok == 0 {
                    0
                } else {
                    (done_tok * 100 / total_tok).min(100)
                };
                ("\x1b[96m", format!("{pct}%"))
            }
            ShadowState::Stale => ("\x1b[93m", "stale".to_string()),
            ShadowState::Queued => ("\x1b[38;5;244m", "queue".to_string()),
            ShadowState::Error(_) => ("\x1b[91m", "err".to_string()),
        };
        let name_budget = sidebar_w.saturating_sub(tag.len() + 5).max(8);
        let short = truncate_chars(&e.rel_path, name_budget);
        let pad_len = sidebar_w.saturating_sub(display_width(&short) + tag.len() + 4);
        lines.push((
            ansi,
            format!(" {} {short}{}{tag} ", e.status.glyph(), " ".repeat(pad_len)),
        ));
    }

    lines
}

fn draw_permission_modal(frame: &mut String, modal: &PendingPermission, w: usize, h: usize) {
    let box_w = w.saturating_sub(8).clamp(44, 72);
    let inner_w = box_w - 2;
    let rows = vec![
        format!(" Tool   : {}", modal.call.tool_name()),
        format!(" Target : {}", truncate_chars(&modal.detail, inner_w.saturating_sub(10))),
        format!(" Reason : {}", truncate_chars(&modal.reason, inner_w.saturating_sub(10))),
        String::new(),
        "   [Y] Allow once   [A] Allow session   [N] Deny".to_string(),
        "        (GPU idle shadow lane stays active)".to_string(),
    ];
    let box_h = rows.len() + 2;
    let top = (h.saturating_sub(box_h)) / 2 + 1;
    let left = (w.saturating_sub(box_w)) / 2 + 1;

    let title = " PERMISSION REQUIRED ";
    let side = inner_w.saturating_sub(title.len());
    let l_eq = "═".repeat(side / 2);
    let r_eq = "═".repeat(side - side / 2);

    frame.push_str(&format!(
        "\x1b[{top};{left}H\x1b[48;5;235m\x1b[1;93m╔{l_eq}{title}{r_eq}╗\x1b[0m"
    ));
    for (i, line) in rows.iter().enumerate() {
        let r = top + 1 + i;
        let color = if i == 4 {
            "\x1b[48;5;235m\x1b[1;97m"
        } else if i == 5 {
            "\x1b[48;5;235m\x1b[38;5;246m"
        } else {
            "\x1b[48;5;235m\x1b[97m"
        };
        frame.push_str(&format!(
            "\x1b[{r};{left}H\x1b[48;5;235m\x1b[1;93m║{color}{}\x1b[1;93m║\x1b[0m",
            pad_plain(line, inner_w)
        ));
    }
    let bot = top + box_h - 1;
    frame.push_str(&format!(
        "\x1b[{bot};{left}H\x1b[48;5;235m\x1b[1;93m╚{}╝\x1b[0m",
        "═".repeat(inner_w)
    ));
}

// =============================================================================
// Public TUI & `--plain` Event Loops
// =============================================================================

#[allow(clippy::too_many_arguments)]
pub fn run_tui_loop(
    workdir_name: String,
    model_short: String,
    kv_mode_label: String,
    effort: f32,
    max_ctx: usize,
    policy: PermissionPolicy,
    shadow: Arc<Mutex<ShadowStore>>,
    worker: WorkerHandle,
) -> Result<(), String> {
    let _guard = TerminalGuard::enter()?;
    let mut app = AgentApp::new(
        workdir_name,
        model_short,
        kv_mode_label,
        effort,
        max_ctx,
        policy,
        shadow,
        worker,
        false,
    );

    render_frame(&mut app);

    while !app.should_quit {
        let mut dirty = app.drain_worker_events();

        if let Some(key) = poll_key(30) {
            dirty = true;
            if app.pending_modal.is_some() {
                match key {
                    KeyEvent::Char('y') | KeyEvent::Char('Y') => app.resolve_modal(true, false),
                    KeyEvent::Char('a') | KeyEvent::Char('A') => app.resolve_modal(true, true),
                    KeyEvent::Char('n') | KeyEvent::Char('N') | KeyEvent::Esc => {
                        app.resolve_modal(false, false);
                    }
                    KeyEvent::CtrlC => {
                        app.resolve_modal(false, false);
                    }
                    _ => {}
                }
            } else {
                match key {
                    KeyEvent::CtrlC => {
                        if app.generating {
                            app.worker.request_cancel_generation();
                        } else if !app.input.is_empty() {
                            app.input.clear();
                            app.cursor_char = 0;
                        } else {
                            app.should_quit = true;
                        }
                    }
                    KeyEvent::CtrlD => {
                        if app.input.is_empty() {
                            app.should_quit = true;
                        } else {
                            app.delete_at_cursor();
                        }
                    }
                    KeyEvent::Enter => {
                        let line = std::mem::take(&mut app.input);
                        app.cursor_char = 0;
                        app.submit_input(line);
                    }
                    KeyEvent::Backspace => app.backspace(),
                    KeyEvent::Delete => app.delete_at_cursor(),
                    KeyEvent::Left => {
                        app.cursor_char = app.cursor_char.saturating_sub(1);
                    }
                    KeyEvent::Right => {
                        app.cursor_char = (app.cursor_char + 1).min(app.input_char_len());
                    }
                    KeyEvent::Home => app.cursor_char = 0,
                    KeyEvent::End => app.cursor_char = app.input_char_len(),
                    KeyEvent::Up => app.history_prev(),
                    KeyEvent::Down => app.history_next(),
                    KeyEvent::PageUp => {
                        app.scroll_offset = app.scroll_offset.saturating_add(10);
                    }
                    KeyEvent::PageDown => {
                        app.scroll_offset = app.scroll_offset.saturating_sub(10);
                    }
                    KeyEvent::AltUp => {
                        app.scroll_offset = app.scroll_offset.saturating_add(3);
                    }
                    KeyEvent::AltDown => {
                        app.scroll_offset = app.scroll_offset.saturating_sub(3);
                    }
                    KeyEvent::CtrlU => {
                        app.input.clear();
                        app.cursor_char = 0;
                    }
                    KeyEvent::CtrlK => {
                        let b = app.char_to_byte_idx(app.cursor_char);
                        app.input.truncate(b);
                    }
                    KeyEvent::CtrlW => app.delete_word_back(),
                    KeyEvent::CtrlL => {}
                    KeyEvent::Esc => {
                        app.scroll_offset = 0;
                    }
                    KeyEvent::Char(c) => app.insert_char(c),
                }
            }
        } else if app.generating || app.running_cmd.is_some() {
            // Keep smooth timer/spinner updates while busy
            dirty = true;
        }

        if dirty {
            render_frame(&mut app);
        }
    }

    drop(_guard);
    app.worker.shutdown();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_plain_loop(
    workdir_name: String,
    model_short: String,
    kv_mode_label: String,
    effort: f32,
    max_ctx: usize,
    policy: PermissionPolicy,
    shadow: Arc<Mutex<ShadowStore>>,
    worker: WorkerHandle,
) -> Result<(), String> {
    let mut app = AgentApp::new(
        workdir_name,
        model_short,
        kv_mode_label,
        effort,
        max_ctx,
        policy,
        shadow,
        worker,
        true,
    );

    let stdin = io::stdin();
    let mut reader = stdin.lock();

    while !app.should_quit {
        app.drain_worker_events();
        print!("\ninkling> ");
        let _ = io::stdout().flush();

        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                app.submit_input(line);
                // Drive generation, permission prompts, and tool execution to completion
                while !app.should_quit && app.is_busy() {
                    app.drain_worker_events();
                    if let Some(modal) = app.pending_modal.clone() {
                        println!(
                            "\n[PERMISSION REQUIRED] tool={} target={} ({})",
                            modal.call.tool_name(),
                            modal.detail,
                            modal.reason
                        );
                        print!("  [y] Allow once  [a] Allow session  [n] Deny: ");
                        let _ = io::stdout().flush();
                        let mut ans = String::new();
                        if reader.read_line(&mut ans).unwrap_or(0) == 0 {
                            app.resolve_modal(false, false);
                        } else {
                            match ans.trim().to_ascii_lowercase().as_str() {
                                "y" | "yes" => app.resolve_modal(true, false),
                                "a" | "always" | "session" => app.resolve_modal(true, true),
                                _ => app.resolve_modal(false, false),
                            }
                        }
                    } else {
                        std::thread::sleep(Duration::from_millis(20));
                    }
                }
            }
            Err(e) => {
                eprintln!("[harness] stdin error: {e}");
                break;
            }
        }
    }

    app.worker.shutdown();
    Ok(())
}
