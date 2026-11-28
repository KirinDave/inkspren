//! Single-Engine Cooperative GPU Worker Thread.
//!
//! Owns the ONLY `Engine` + `Tokenizer` instance in the process (100% OOM-safe — never spawns a
//! second 16.3 GiB model!):
//! - Priority 1 (Foreground): user prompts, `.ikv` stitch mounting, and streaming decode run at
//!   100% native Metal speed with zero GPU contention whenever `fg_urgent` is set.
//! - Priority 2 (Idle Background Shadow Compiler): ONLY while foreground is completely idle
//!   (user typing, waiting on permission modal, or waiting on an approved child shell command),
//!   backs up foreground KV safely (capped at `<= 512 MiB` / `16K` tok; automatically pauses if
//!   active context exceeds the cap so foreground KV is NEVER clobbered!) and compiles queued /
//!   stale files into `.shadow-ikv/<hash>.ikv` in preemptible 256-token chunks (`< 200 ms` yield).

use crate::harness::shadow::{read_indexable_file, ShadowState, ShadowStore};
use crate::harness::telemetry::{fmt_tok_compact, TokenTelemetry};
use crate::ikv::{
    self, format_file_document, kv_bits_to_format, pack_tokens_to_ikv_preemptible,
    stitch_ikv_into_kv256k, stitch_mounted_ikvs, MountedIkv, PackOutcome,
};
use inkling::engine::{Engine, HD, NKV, N_SLOT};
use inkling::kv256k::{DuoHeadConfig, Kv256kConfig, Kv256kPool, Kv256kSession};
use inkling::sampler::Sampler;
use inkling::tokenizer::Tokenizer;
use objc2_metal::{MTLBuffer, MTLCommandBuffer};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Safe RAM cap for foreground KV backup during idle background compilation (`512 MiB`).
const FG_BACKUP_MAX_BYTES: usize = 512 * 1024 * 1024;
/// Safe token cap for foreground KV backup (`16K` tokens).
const FG_BACKUP_MAX_TOKS: usize = 16384;
/// Preemptible chunk size for idle background `.ikv` compilation (`< 200 ms` yield granularity).
const IDLE_PACK_CHUNK_TOKS: usize = 256;

#[derive(Clone, Debug)]
pub struct WorkerConfig {
    pub model: String,
    pub ctx: usize,
    pub kv_bits: u32,
    pub effort: f32,
    pub max_new: usize,
    pub temp: f32,
    pub no_shadow: bool,
    pub sparse: bool,
    pub top_k_pages: usize,
    pub system_prompt: String,
}

#[derive(Clone, Debug)]
pub enum ToolResultItem {
    Text {
        tool: String,
        #[allow(dead_code)]
        target: String,
        body: String,
    },
    MountIkv {
        tool: String,
        rel_path: String,
        ikv_path: PathBuf,
    },
}

#[derive(Clone, Debug)]
pub enum WorkerCmd {
    UserMessage { text: String },
    ToolResultsBatch { items: Vec<ToolResultItem> },
    MountFile {
        rel_path: String,
        abs_path: PathBuf,
        ikv_path: Option<PathBuf>,
    },
    PackNow,
    SetEffort(f32),
    ClearSession,
    Shutdown,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShadowWorkerStatus {
    Idle,
    Packing {
        rel_path: String,
        done_tok: usize,
        total_tok: usize,
    },
    PausedGpuActive,
    PausedCtxCap {
        fg_pos: usize,
    },
    Disabled,
}

#[derive(Clone, Debug)]
pub enum WorkerEvent {
    Ready {
        vocab: usize,
        max_ctx: usize,
        kv_mode_label: String,
    },
    InitError(String),
    ShadowStatus(ShadowWorkerStatus),
    ShadowFilePacked {
        rel_path: String,
        tokens: usize,
        disk_bytes: u64,
        ms: f64,
    },
    Telemetry(TokenTelemetry),
    IkvMounted {
        rel_path: String,
        tokens: usize,
        stitch_ms: f64,
        disk_bytes: u64,
        from_tool: bool,
    },
    StreamStart,
    StreamDelta {
        thinking: String,
        text: String,
    },
    TurnComplete {
        thinking: String,
        text: String,
        native_tool_calls: Vec<(String, String)>,
        gen_toks: usize,
        gen_tps: f64,
        ttft_ms: f64,
        cancelled: bool,
        hit_max_new: bool,
    },
    Info(String),
    Error(String),
}

pub struct WorkerHandle {
    pub cmd_tx: Sender<WorkerCmd>,
    pub evt_rx: Receiver<WorkerEvent>,
    pub fg_urgent: Arc<AtomicBool>,
    pub cancel_gen: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl WorkerHandle {
    pub fn spawn(cfg: WorkerConfig, shadow: Arc<Mutex<ShadowStore>>) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
        let (evt_tx, evt_rx) = mpsc::channel::<WorkerEvent>();
        let fg_urgent = Arc::new(AtomicBool::new(false));
        let cancel_gen = Arc::new(AtomicBool::new(false));

        let fg_flag = Arc::clone(&fg_urgent);
        let cancel_flag = Arc::clone(&cancel_gen);

        let join = std::thread::Builder::new()
            .name("inkling-gpu-worker".to_string())
            .spawn(move || {
                run_worker_thread(cfg, shadow, cmd_rx, evt_tx, fg_flag, cancel_flag);
            })
            .expect("spawn gpu worker thread");

        Self {
            cmd_tx,
            evt_rx,
            fg_urgent,
            cancel_gen,
            join: Some(join),
        }
    }

    pub fn send_fg(&self, cmd: WorkerCmd) {
        self.fg_urgent.store(true, Ordering::Release);
        let _ = self.cmd_tx.send(cmd);
    }

    pub fn send_bg_hint(&self, cmd: WorkerCmd) {
        let _ = self.cmd_tx.send(cmd);
    }

    pub fn request_cancel_generation(&self) {
        self.cancel_gen.store(true, Ordering::Release);
    }

    pub fn shutdown(mut self) {
        self.cancel_gen.store(true, Ordering::Release);
        self.fg_urgent.store(true, Ordering::Release);
        let _ = self.cmd_tx.send(WorkerCmd::Shutdown);
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
    }
}

// =============================================================================
// Bounded, Stride-Safe Foreground KV Backup (`<= 512 MiB` / `16K` tok)
// =============================================================================

struct FgKvBackup {
    fg_pos: usize,
    saved_swa_cap: usize,
    cs_and_swa: (Vec<u8>, Vec<u8>),
    kv_full_compact: Vec<u8>,
    toks: Vec<u32>,
}

impl FgKvBackup {
    /// Snapshot active foreground KV (`kv_full[0..fg_pos]` + `eng.snapshot()` + `toks[0..fg_pos]`)
    /// ONLY if it stays within `FG_BACKUP_MAX_BYTES` (512 MiB) and `FG_BACKUP_MAX_TOKS` (16K).
    /// Returns `None` if active foreground context exceeds the safe RAM cap.
    fn capture(eng: &Engine, fg_pos: usize) -> Option<Self> {
        if fg_pos == 0 || fg_pos > FG_BACKUP_MAX_TOKS {
            return None;
        }
        let n_swa = eng.slot_kind.iter().filter(|k| k.0).count();
        let n_full = N_SLOT - n_swa;
        let eb = if eng.kv8 { 1usize } else { 2usize };
        let full_bytes = n_full * 2 * NKV * fg_pos * HD * eb;
        let swa_bytes = eng.kv_swa.borrow().length();
        let cs_bytes = eng.cs.length();
        let total = full_bytes
            .saturating_add(swa_bytes)
            .saturating_add(cs_bytes);
        if total > FG_BACKUP_MAX_BYTES {
            return None;
        }

        let saved_swa_cap = eng.swa_cap.get();
        let cs_and_swa = eng.snapshot();

        let full_cap = eng.full_cap.get();
        let mut kv_full_compact = vec![0u8; full_bytes];
        let row_bytes = fg_pos * HD * eb;
        let stride_bytes = full_cap * HD * eb;
        {
            let fkv = eng.kv_full.borrow();
            let src = fkv.contents().as_ptr() as *const u8;
            let dst = kv_full_compact.as_mut_ptr();
            for blk in 0..(n_full * 2 * NKV) {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.add(blk * stride_bytes),
                        dst.add(blk * row_bytes),
                        row_bytes,
                    );
                }
            }
        }

        let mut toks = Vec::with_capacity(fg_pos);
        for i in 0..fg_pos {
            toks.push(eng.token_at(i));
        }

        Some(Self {
            fg_pos,
            saved_swa_cap,
            cs_and_swa,
            kv_full_compact,
            toks,
        })
    }

    /// Restore foreground KV state cleanly back into `eng`, handling any `swa_cap` / `full_cap`
    /// growth that occurred while background shadow packing ran. Drops backup RAM immediately.
    fn restore(self, eng: &Engine) {
        eng.reserve(self.fg_pos.max(1), false);
        let n_swa = eng.slot_kind.iter().filter(|k| k.0).count();
        let n_full = N_SLOT - n_swa;
        let eb = if eng.kv8 { 1usize } else { 2usize };

        let cur_swa_cap = eng.swa_cap.get();
        if cur_swa_cap == self.saved_swa_cap {
            eng.restore(&self.cs_and_swa);
        } else {
            // `swa_cap` grew from `< EXT` to a larger capacity; since `fg_pos <= saved_swa_cap < EXT`,
            // every live SWA position `p < fg_pos` maps identically (`p % cap == p`) in each block!
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.cs_and_swa.0.as_ptr(),
                    eng.cs.contents().as_ptr() as *mut u8,
                    self.cs_and_swa.0.len(),
                );
                let skv = eng.kv_swa.borrow();
                let src = self.cs_and_swa.1.as_ptr();
                let dst = skv.contents().as_ptr() as *mut u8;
                let old_stride = self.saved_swa_cap * HD * eb;
                let new_stride = cur_swa_cap * HD * eb;
                for blk in 0..(n_swa * 2 * NKV) {
                    std::ptr::copy_nonoverlapping(
                        src.add(blk * old_stride),
                        dst.add(blk * new_stride),
                        old_stride,
                    );
                }
            }
        }

        let cur_full_cap = eng.full_cap.get();
        let row_bytes = self.fg_pos * HD * eb;
        let stride_bytes = cur_full_cap * HD * eb;
        {
            let fkv = eng.kv_full.borrow();
            let src = self.kv_full_compact.as_ptr();
            let dst = fkv.contents().as_ptr() as *mut u8;
            for blk in 0..(n_full * 2 * NKV) {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.add(blk * row_bytes),
                        dst.add(blk * stride_bytes),
                        row_bytes,
                    );
                }
            }
        }

        eng.set_tokens(0, &self.toks);
    }
}

// =============================================================================
// Foreground Session Helpers
// =============================================================================

struct FgState {
    pos: usize,
    pending: Option<u32>,
    /// True if the previous assistant turn stopped early (Ctrl+C or max_new) without emitting EOS,
    /// so we should emit `<|end_message|>` before opening the next user/system turn.
    needs_close_model: bool,
    initialized: bool,
    effort: f32,
    telemetry: TokenTelemetry,
    backup: Option<FgKvBackup>,
}

impl FgState {
    fn new(max_ctx: usize, effort: f32) -> Self {
        Self {
            pos: 0,
            pending: None,
            needs_close_model: false,
            initialized: false,
            effort,
            telemetry: TokenTelemetry::new(max_ctx),
            backup: None,
        }
    }

    fn ensure_restored(&mut self, eng: &Engine) {
        if let Some(bk) = self.backup.take() {
            bk.restore(eng);
        }
    }

    fn clear(&mut self, eng: &Engine) {
        self.backup = None;
        self.pos = 0;
        self.pending = None;
        self.needs_close_model = false;
        self.initialized = false;
        self.telemetry.clear();
        eng.reset();
    }
}

fn format_effort(e: f32) -> String {
    let clamped = e.clamp(0.0, 1.0);
    if clamped == 0.0 {
        "0".to_string()
    } else {
        format!("{clamped:.2}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}

fn build_initial_system_text(system_prompt: &str, effort: f32) -> String {
    let eff = format_effort(effort);
    let tool_specs = crate::harness::tools::build_tool_declare_json();
    format!(
        "<|message_system|>tool_declare<|content_xml|>{tool_specs}<|end_message|>\
         <|message_system|><|content_text|>{system_prompt}<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: {eff}<|end_message|>"
    )
}

struct SparseBackend<'a> {
    pool: Kv256kPool<'a>,
    sess: Kv256kSession,
}

enum PrefillFirst {
    Greedy(u32),
    Logits(Vec<f32>),
    DenseEngine(u32),
}

/// Prefill `toks` (preceded by any pending sampled token) at `fg.pos`, advancing `fg.pos`.
/// If `logits_end` is true, computes logits / argmax for the last token.
#[allow(clippy::too_many_arguments)]
fn fg_prefill(
    eng: &Engine,
    mut sparse: Option<&mut SparseBackend<'_>>,
    fg: &mut FgState,
    toks: &[u32],
    is_sys: bool,
    logits_end: bool,
    temp: f32,
) -> Result<Option<PrefillFirst>, String> {
    let mut all: Vec<u32> = fg.pending.take().into_iter().collect();
    let pending_added = all.len();
    all.extend_from_slice(toks);
    if all.is_empty() {
        return Ok(None);
    }

    if let Some(sb) = sparse.as_deref_mut() {
        let end = fg.pos + all.len();
        if end + 4 >= sb.pool.cfg.max_ctx {
            return Err(format!(
                "context window full ({end} / {} tok); run /clear to reset session",
                sb.pool.cfg.max_ctx
            ));
        }
        let mut out_first: Option<PrefillFirst> = None;
        let last_idx = all.len() - 1;
        for (i, &t) in all.iter().enumerate() {
            let is_last = i == last_idx;
            if is_last && logits_end {
                if temp <= 0.0 {
                    let pred = sb.pool.step_one(&mut sb.sess, t, true)?;
                    out_first = Some(PrefillFirst::Greedy(pred));
                } else {
                    sb.sess.next_tok = t;
                    let logits = sb.pool.step_single_logits(&mut sb.sess)?;
                    out_first = Some(PrefillFirst::Logits(logits));
                }
            } else {
                sb.pool.step_one(&mut sb.sess, t, false)?;
            }
        }
        fg.pos = sb.sess.pos;
        let new_non_pending = all.len().saturating_sub(pending_added);
        if is_sys {
            fg.telemetry.sys_tok += new_non_pending;
        } else {
            fg.telemetry.raw_text_tok += new_non_pending;
        }
        return Ok(out_first);
    }

    let end = fg.pos + all.len();
    if end + 4 >= eng.max_ctx {
        return Err(format!(
            "context window full ({end} / {} tok); run /clear to reset session",
            eng.max_ctx
        ));
    }
    eng.reserve(end + 64, true);
    eng.set_tokens(fg.pos, &all);

    if all.len() == 1 {
        // Single-token advance: decode step avoids batch-arena allocation & runs fast matvec kernels.
        eng.step(fg.pos, logits_end, logits_end).waitUntilCompleted();
    } else {
        eng.ensure_batch(all.len().min(eng.chunk));
        let mut p0 = fg.pos;
        let mut last = None;
        while p0 < end {
            let t = (end - p0).min(eng.chunk);
            let cb = eng.gpu.cmd();
            let at_end = p0 + t == end;
            eng.encode_prefill(&cb, p0, t, logits_end && at_end, logits_end && at_end);
            cb.commit();
            last = Some(cb);
            p0 += t;
        }
        if let Some(cb) = last {
            cb.waitUntilCompleted();
        }
    }
    fg.pos = end;
    let new_non_pending = all.len().saturating_sub(pending_added);
    if is_sys {
        fg.telemetry.sys_tok += new_non_pending;
    } else {
        fg.telemetry.raw_text_tok += new_non_pending;
    }
    if logits_end {
        Ok(Some(PrefillFirst::DenseEngine(eng.token_at(end))))
    } else {
        Ok(None)
    }
}

fn ensure_system_initialized(
    eng: &Engine,
    mut sparse: Option<&mut SparseBackend<'_>>,
    tk: &Tokenizer,
    cfg: &WorkerConfig,
    fg: &mut FgState,
) -> Result<(), String> {
    if fg.initialized {
        return Ok(());
    }
    let sys_text = build_initial_system_text(&cfg.system_prompt, fg.effort);
    let sys_toks = tk.encode(&sys_text, true);

    if let Some(sb) = sparse.as_deref_mut() {
        // Fast batched prefill of initial system prompt on transient `eng` scratch (~150 ms),
        // calibrate `K_DC_MEAN`, load straight into `Kv256kPool`, and immediately shrink `eng`!
        let prev_tail = eng.tail.get();
        eng.tail.set(false);
        eng.reset();
        eng.reserve(sys_toks.len().max(64) + 64, false);
        eng.ensure_batch(sys_toks.len().min(eng.chunk));
        eng.set_tokens(0, &sys_toks);
        let mut p0 = 0usize;
        while p0 < sys_toks.len() {
            let t = (sys_toks.len() - p0).min(eng.chunk);
            let cb = eng.gpu.cmd();
            eng.encode_prefill(&cb, p0, t, false, false);
            cb.commit();
            cb.waitUntilCompleted();
            p0 += t;
        }
        eng.release_batch();
        eng.tail.set(prev_tail);

        sb.pool.calibrate_dc_mean_from_engine(sys_toks.len());
        sb.pool
            .load_session_from_engine(&mut sb.sess, sys_toks.len(), 0)?;
        eng.shrink_kv();

        fg.pos = sb.sess.pos;
        fg.telemetry.sys_tok = sys_toks.len();
        fg.initialized = true;
        return Ok(());
    }

    eng.reset();
    fg_prefill(eng, None, fg, &sys_toks, true, false, cfg.temp)?;
    fg.initialized = true;
    Ok(())
}

/// Mount an `.ikv` cartridge right at `fg.pos` inside an active user/tool message turn.
fn fg_stitch_ikv(
    eng: &Engine,
    mut sparse: Option<&mut SparseBackend<'_>>,
    fg: &mut FgState,
    ikv_path: &PathBuf,
) -> Result<(usize, f64, u64), String> {
    let p_str = ikv_path.to_string_lossy().to_string();
    let t0 = Instant::now();
    let cart = MountedIkv::open(&p_str)?;
    cart.validate_for_engine(eng)?;
    let n_toks = cart.n_tokens();
    let disk_bytes = cart.file_bytes;

    let st = if let Some(sb) = sparse.as_deref_mut() {
        stitch_ikv_into_kv256k(eng, &mut sb.pool, &mut sb.sess, &cart)?
    } else {
        let new_end = fg.pos + n_toks;
        if new_end + 128 >= eng.max_ctx {
            return Err(format!(
                "mounting {} ({n_toks} tok) would exceed ctx {} (current {})",
                cart.header.source_name, eng.max_ctx, fg.pos
            ));
        }
        eng.reserve(new_end + 64, true);
        stitch_mounted_ikvs(eng, &[cart], fg.pos, 0)?
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    fg.pos = st.end_pos;
    fg.telemetry.mounted_ikv_tok += st.mounted_tokens;
    fg.telemetry.mounted_ikv_bytes += disk_bytes;
    fg.telemetry.mounted_stitch_ms_tenths += (elapsed_ms * 10.0).round() as u64;
    Ok((st.mounted_tokens, elapsed_ms, disk_bytes))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecodeMode {
    /// Right after `<|message_model|>`: captures optional native tool name before `<|content_*|>`.
    Header,
    Thinking,
    Text,
    ToolJson,
    ToolText,
}

struct StreamDecoder {
    buf: Vec<u8>,
    mode: DecodeMode,
    header_name: String,
    tool_payload: String,
    tool_progress_marks: usize,
    full_thinking: String,
    full_text: String,
    native_tool_calls: Vec<(String, String)>,
}

impl StreamDecoder {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            mode: DecodeMode::Header,
            header_name: String::new(),
            tool_payload: String::new(),
            tool_progress_marks: 0,
            full_thinking: String::new(),
            full_text: String::new(),
            native_tool_calls: Vec::new(),
        }
    }

    fn flush_open_tool_call(&mut self) {
        if matches!(self.mode, DecodeMode::ToolJson | DecodeMode::ToolText) {
            let payload = std::mem::take(&mut self.tool_payload);
            let hint = self.header_name.trim().to_string();
            if !payload.trim().is_empty() || !hint.is_empty() {
                self.native_tool_calls.push((hint, payload));
            }
        }
    }

    fn finish(&mut self) {
        self.flush_open_tool_call();
    }

    fn push(&mut self, tk: &Tokenizer, tok: u32) -> (String, String) {
        if tk.is_special(tok) {
            self.buf.clear();
            let raw = tk.decode_bytes(tok);
            let s = String::from_utf8_lossy(&raw);
            match s.as_ref() {
                "<|message_model|>" => {
                    self.flush_open_tool_call();
                    self.mode = DecodeMode::Header;
                    self.header_name.clear();
                    self.tool_payload.clear();
                    self.tool_progress_marks = 0;
                    return (String::new(), String::new());
                }
                "<|content_thinking|>" => {
                    self.mode = DecodeMode::Thinking;
                    self.header_name.clear();
                    return (String::new(), String::new());
                }
                "<|content_text|>" => {
                    self.mode = DecodeMode::Text;
                    self.header_name.clear();
                    return (String::new(), String::new());
                }
                "<|content_invoke_tool_json|>" => {
                    self.mode = DecodeMode::ToolJson;
                    self.tool_payload.clear();
                    self.tool_progress_marks = 0;
                    let label = self.header_name.trim();
                    let note = if label.is_empty() {
                        " [calling tool...]".to_string()
                    } else {
                        format!(" [calling {label}...]")
                    };
                    return (note, String::new());
                }
                "<|content_invoke_tool_text|>" => {
                    self.mode = DecodeMode::ToolText;
                    self.tool_payload.clear();
                    self.tool_progress_marks = 0;
                    let label = self.header_name.trim();
                    let note = if label.is_empty() {
                        " [calling tool...]".to_string()
                    } else {
                        format!(" [calling {label}...]")
                    };
                    return (note, String::new());
                }
                "<|end_message|>" | "<|content_model_end_sampling|>" => {
                    self.flush_open_tool_call();
                    self.mode = DecodeMode::Header;
                    self.header_name.clear();
                    self.tool_payload.clear();
                    self.tool_progress_marks = 0;
                    return (String::new(), String::new());
                }
                _ => return (String::new(), String::new()),
            }
        }
        let bytes = tk.decode_bytes(tok);
        self.buf.extend_from_slice(&bytes);
        let valid = match std::str::from_utf8(&self.buf) {
            Ok(_) => self.buf.len(),
            Err(e) => e.valid_up_to(),
        };
        let emitted = if valid > 0 {
            let s = std::str::from_utf8(&self.buf[..valid])
                .unwrap_or("")
                .to_string();
            self.buf.drain(..valid);
            s
        } else {
            if self.buf.len() > 8 {
                self.buf.clear();
            }
            return (String::new(), String::new());
        };
        match self.mode {
            DecodeMode::Header => {
                self.header_name.push_str(&emitted);
                (String::new(), String::new())
            }
            DecodeMode::Thinking => {
                self.full_thinking.push_str(&emitted);
                (emitted, String::new())
            }
            DecodeMode::Text => {
                self.full_text.push_str(&emitted);
                (String::new(), emitted)
            }
            DecodeMode::ToolJson | DecodeMode::ToolText => {
                self.tool_payload.push_str(&emitted);
                let marks = self.tool_payload.len() / 256;
                if marks > self.tool_progress_marks {
                    self.tool_progress_marks = marks;
                    (".".to_string(), String::new())
                } else {
                    (String::new(), String::new())
                }
            }
        }
    }
}

/// Pipelined dense or `Kv256k-Sparse` decode with live streaming deltas and per-token `cancel_gen`.
#[allow(clippy::too_many_arguments)]
fn fg_generate(
    eng: &Engine,
    mut sparse: Option<&mut SparseBackend<'_>>,
    tk: &Tokenizer,
    cfg: &WorkerConfig,
    fg: &mut FgState,
    first: PrefillFirst,
    ttft_ms: f64,
    cancel_gen: &AtomicBool,
    evt_tx: &Sender<WorkerEvent>,
) {
    let _ = evt_tx.send(WorkerEvent::StreamStart);
    cancel_gen.store(false, Ordering::Release);

    let active_max_ctx = sparse
        .as_ref()
        .map(|s| s.pool.cfg.max_ctx)
        .unwrap_or(eng.max_ctx);
    let max_gen = cfg
        .max_new
        .min(active_max_ctx.saturating_sub(fg.pos + 4));
    if max_gen == 0 {
        let _ = evt_tx.send(WorkerEvent::TurnComplete {
            thinking: String::new(),
            text: "(context full; run /clear)".to_string(),
            native_tool_calls: Vec::new(),
            gen_toks: 0,
            gen_tps: 0.0,
            ttft_ms,
            cancelled: false,
            hit_max_new: false,
        });
        return;
    }

    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42);
    let mut sampler = Sampler::new(cfg.temp, 64, 0.95, eng.softcap, seed);
    let eos = tk.eos;
    let mut dec = StreamDecoder::new();

    if sparse.is_none() {
        eng.release_batch();
    }
    let t0 = Instant::now();
    let mut tok = match first {
        PrefillFirst::Greedy(t) => t,
        PrefillFirst::Logits(lg) => sampler.sample(&lg),
        PrefillFirst::DenseEngine(g) => {
            if sampler.greedy() {
                g
            } else {
                sampler.sample(eng.logits())
            }
        }
    };
    let mut n = 1usize;
    let mut cancelled = cancel_gen.load(Ordering::Acquire);

    let emit_tok = |t: u32, dec: &mut StreamDecoder| {
        if t == eos {
            return;
        }
        let (dt, dx) = dec.push(tk, t);
        if !dt.is_empty() || !dx.is_empty() {
            let _ = evt_tx.send(WorkerEvent::StreamDelta {
                thinking: dt,
                text: dx,
            });
        }
    };

    if tok != eos && !cancelled {
        emit_tok(tok, &mut dec);
    }

    let ctx_left = |pos: usize| active_max_ctx.saturating_sub(pos + 1);
    let mut stop = tok == eos || cancelled || n >= max_gen || ctx_left(fg.pos) < 3;

    if let Some(sb) = sparse.as_deref_mut() {
        while !stop {
            let next_res = if sampler.greedy() {
                sb.pool.step_one(&mut sb.sess, tok, true)
            } else {
                sb.sess.next_tok = tok;
                sb.pool
                    .step_single_logits(&mut sb.sess)
                    .map(|lg| sampler.sample(&lg))
            };
            match next_res {
                Ok(next_tok) => {
                    fg.pos = sb.sess.pos;
                    tok = next_tok;
                    n += 1;
                    cancelled = cancel_gen.load(Ordering::Acquire);
                    if tok != eos && !cancelled {
                        emit_tok(tok, &mut dec);
                    }
                    stop = tok == eos || cancelled || n >= max_gen || ctx_left(fg.pos) < 3;
                }
                Err(e) => {
                    let _ = evt_tx.send(WorkerEvent::Error(format!("Kv256k step error: {e}")));
                    break;
                }
            }
        }
        fg.pending = Some(tok);
    } else if sampler.greedy() {
        if stop {
            fg.pending = Some(tok);
        } else {
            eng.set_tokens(fg.pos, &[tok]);
            let mut inflight: VecDeque<(usize, _)> = VecDeque::new();
            eng.gen_reserve(fg.pos);
            inflight.push_back((fg.pos, eng.step(fg.pos, true, true)));
            loop {
                if inflight.len() < 2 {
                    let pos = inflight.back().unwrap().0 + 1;
                    if pos >= eng.gen_capacity() {
                        for (_, cb) in inflight.iter() {
                            cb.waitUntilCompleted();
                        }
                        eng.gen_reserve(pos);
                    }
                    inflight.push_back((pos, eng.step(pos, true, true)));
                }
                let (pos, cb) = inflight.pop_front().unwrap();
                cb.waitUntilCompleted();
                fg.pos = pos + 1;
                tok = eng.token_at(pos + 1);
                n += 1;
                cancelled = cancel_gen.load(Ordering::Acquire);
                if tok != eos && !cancelled {
                    emit_tok(tok, &mut dec);
                }
                stop = tok == eos || cancelled || n >= max_gen || ctx_left(fg.pos) < 3;
                if stop {
                    match inflight.pop_front() {
                        Some((p2, cb2)) => {
                            cb2.waitUntilCompleted();
                            fg.pos = p2 + 1;
                            fg.pending = None;
                        }
                        None => {
                            fg.pending = Some(tok);
                        }
                    }
                    break;
                }
            }
        }
    } else {
        while !stop {
            eng.set_tokens(fg.pos, &[tok]);
            eng.gen_reserve(fg.pos);
            eng.step(fg.pos, true, false).waitUntilCompleted();
            fg.pos += 1;
            tok = sampler.sample(eng.logits());
            n += 1;
            cancelled = cancel_gen.load(Ordering::Acquire);
            if tok != eos && !cancelled {
                emit_tok(tok, &mut dec);
            }
            stop = tok == eos || cancelled || n >= max_gen || ctx_left(fg.pos) < 2;
        }
        fg.pending = Some(tok);
    }

    dec.finish();
    let hit_max_new = !cancelled && tok != eos && n >= max_gen;
    fg.needs_close_model = tok != eos;
    fg.telemetry.generated_tok += n;
    let gen_secs = t0.elapsed().as_secs_f64().max(1e-9);
    let gen_tps = n as f64 / gen_secs;
    let _ = evt_tx.send(WorkerEvent::Telemetry(fg.telemetry.clone()));
    let _ = evt_tx.send(WorkerEvent::TurnComplete {
        thinking: dec.full_thinking.trim().to_string(),
        text: dec.full_text.trim().to_string(),
        native_tool_calls: dec.native_tool_calls,
        gen_toks: n,
        gen_tps,
        ttft_ms,
        cancelled,
        hit_max_new,
    });
}

// =============================================================================
// Worker Main Loop (Cooperative Foreground Priority 1 + Idle Shadow Priority 2)
// =============================================================================

fn run_worker_thread(
    cfg: WorkerConfig,
    shadow: Arc<Mutex<ShadowStore>>,
    cmd_rx: Receiver<WorkerCmd>,
    evt_tx: Sender<WorkerEvent>,
    fg_urgent: Arc<AtomicBool>,
    cancel_gen: Arc<AtomicBool>,
) {
    if !std::path::Path::new(&cfg.model).is_file() {
        let _ = evt_tx.send(WorkerEvent::InitError(format!(
            "model file not found: {}",
            cfg.model
        )));
        return;
    }

    let eng_ctx = if cfg.sparse {
        cfg.ctx.clamp(8192, 65536)
    } else {
        cfg.ctx
    };
    let eng = Engine::load(&cfg.model, eng_ctx);
    let tk = Tokenizer::load(&eng.g);
    let kv_format = kv_bits_to_format(cfg.kv_bits);

    let (mut sparse, active_max_ctx, kv_mode_label) = if cfg.sparse && eng.hgemm {
        let pt = if cfg.ctx > 65536 { 128usize } else { 64usize };
        let sparse_bits = if cfg.kv_bits == 4 { 4u32 } else { 3u32 };
        let top_k = cfg.top_k_pages.clamp(1, 128);
        let n_pages = cfg.ctx.div_ceil(pt) + 8;
        let hot_pages = n_pages.min(4096);
        let comp_pb = Kv256kPool::full_comp_page_bytes(pt, sparse_bits);
        let sum_pb = Kv256kPool::summary_page_bytes_for(true);
        let est_bytes = hot_pages * comp_pb + n_pages * sum_pb + (384usize << 20);
        let max_mem_bytes = est_bytes.clamp(1usize << 30, 6usize << 30);
        let pool_cfg = Kv256kConfig {
            max_active_batch: 1,
            max_ctx: cfg.ctx,
            page_toks: pt,
            kv_bits: sparse_bits,
            top_k_pages: top_k,
            use_centroids: true,
            use_wht2_sketch: true,
            use_tiered_swa: true,
            swa_inner_fp16: false,
            use_dc_mean: true,
            duo: DuoHeadConfig::all_retrieval(),
            max_mem_bytes,
            sum_pool_pages: n_pages,
            hot_full_pages: hot_pages,
            chunk_cap: 0,
        };
        match Kv256kPool::try_new(&eng, pool_cfg) {
            Ok(pool) => {
                let bits_tag = if sparse_bits == 4 { "KV4" } else { "K3V2" };
                let lbl = format!(
                    "SPARSE {} ({bits_tag}·TopK={top_k})",
                    fmt_tok_compact(cfg.ctx)
                );
                (
                    Some(SparseBackend {
                        pool,
                        sess: Kv256kSession::new(0),
                    }),
                    cfg.ctx,
                    lbl,
                )
            }
            Err(e) => {
                eprintln!("[harness] Kv256k-Sparse init failed ({e}); falling back to Dense FP16");
                (
                    None,
                    eng.max_ctx,
                    format!("DENSE {}", fmt_tok_compact(eng.max_ctx)),
                )
            }
        }
    } else {
        (
            None,
            eng.max_ctx,
            format!("DENSE {}", fmt_tok_compact(eng.max_ctx)),
        )
    };

    let mut fg = FgState::new(active_max_ctx, cfg.effort);
    let _ = evt_tx.send(WorkerEvent::Ready {
        vocab: eng.n_vocab,
        max_ctx: active_max_ctx,
        kv_mode_label,
    });
    let _ = evt_tx.send(WorkerEvent::Telemetry(fg.telemetry.clone()));

    let mut last_status = if cfg.no_shadow {
        ShadowWorkerStatus::Disabled
    } else {
        ShadowWorkerStatus::Idle
    };
    let _ = evt_tx.send(WorkerEvent::ShadowStatus(last_status.clone()));

    let mut emit_status = |st: ShadowWorkerStatus| {
        if st != last_status {
            last_status = st.clone();
            let _ = evt_tx.send(WorkerEvent::ShadowStatus(st));
        }
    };

    let mut force_pack_burst = false;
    let mut pending_cmd: Option<WorkerCmd> = None;

    loop {
        // ---------------------------------------------------------------------
        // Priority 1: Drain foreground commands immediately!
        // ---------------------------------------------------------------------
        let mut handled_cmd = false;
        while let Some(cmd) = pending_cmd.take().or_else(|| cmd_rx.try_recv().ok()) {
            handled_cmd = true;
            match cmd {
                WorkerCmd::Shutdown => {
                    fg.backup = None;
                    return;
                }
                WorkerCmd::PackNow => {
                    if cfg.no_shadow {
                        let _ = evt_tx.send(WorkerEvent::Info(
                            "shadow compiler disabled (--no-shadow)".to_string(),
                        ));
                    } else {
                        if let Ok(mut st) = shadow.lock() {
                            st.enqueue_all_pending(true);
                        }
                        force_pack_burst = true;
                        let _ = evt_tx.send(WorkerEvent::Info(
                            "queued all pending workspace files for shadow .ikv compilation"
                                .to_string(),
                        ));
                    }
                }
                WorkerCmd::SetEffort(new_eff) => {
                    fg.effort = new_eff.clamp(0.0, 1.0);
                    if fg.initialized {
                        if sparse.is_none() {
                            fg.ensure_restored(&eng);
                        }
                        let eff_s = format_effort(fg.effort);
                        let msg = format!(
                            "<|message_system|><|content_text|>Thinking effort level: {eff_s}<|end_message|>"
                        );
                        let mut toks = Vec::new();
                        if fg.needs_close_model {
                            toks.extend(tk.encode("<|end_message|><|content_model_end_sampling|>", true));
                            fg.needs_close_model = false;
                        }
                        toks.extend(tk.encode(&msg, true));
                        if let Err(e) =
                            fg_prefill(&eng, sparse.as_mut(), &mut fg, &toks, true, false, cfg.temp)
                        {
                            let _ = evt_tx.send(WorkerEvent::Error(e));
                        } else {
                            let _ = evt_tx.send(WorkerEvent::Telemetry(fg.telemetry.clone()));
                        }
                    }
                    let _ = evt_tx.send(WorkerEvent::Info(format!(
                        "thinking effort set to {}",
                        format_effort(fg.effort)
                    )));
                }
                WorkerCmd::ClearSession => {
                    if let Some(sb) = sparse.as_mut() {
                        sb.pool.reset_session(&mut sb.sess);
                        sb.pool.clear_dc_mean();
                    }
                    fg.clear(&eng);
                    let _ = evt_tx.send(WorkerEvent::Telemetry(fg.telemetry.clone()));
                    let _ = evt_tx.send(WorkerEvent::Info("session context cleared".to_string()));
                }
                WorkerCmd::MountFile {
                    rel_path,
                    abs_path,
                    ikv_path,
                } => {
                    emit_status(ShadowWorkerStatus::PausedGpuActive);
                    if sparse.is_none() {
                        fg.ensure_restored(&eng);
                    }

                    // If not yet compiled, compile into `.shadow-ikv/` first (preserving fg KV!).
                    let ready_ikv: Result<PathBuf, String> = if let Some(p) = ikv_path {
                        Ok(p)
                    } else {
                        compile_single_file_foreground(
                            &eng,
                            sparse.is_some(),
                            &tk,
                            &mut fg,
                            &shadow,
                            &rel_path,
                            &abs_path,
                            kv_format,
                            &evt_tx,
                        )
                    };

                    match ready_ikv {
                        Ok(cart_path) => {
                            if let Err(e) =
                                ensure_system_initialized(&eng, sparse.as_mut(), &tk, &cfg, &mut fg)
                            {
                                let _ = evt_tx.send(WorkerEvent::Error(e));
                            } else {
                                let mut open = Vec::new();
                                if fg.needs_close_model {
                                    open.extend(tk.encode("<|end_message|><|content_model_end_sampling|>", true));
                                    fg.needs_close_model = false;
                                }
                                open.extend(tk.encode(
                                    &format!(
                                        "<|message_user|><|content_text|>Mounted reference file `{rel_path}`:\n"
                                    ),
                                    true,
                                ));
                                let close = tk.encode("\n<|end_message|>", true);
                                if let Err(e) = fg_prefill(
                                    &eng,
                                    sparse.as_mut(),
                                    &mut fg,
                                    &open,
                                    false,
                                    false,
                                    cfg.temp,
                                ) {
                                    let _ = evt_tx.send(WorkerEvent::Error(e));
                                } else {
                                    match fg_stitch_ikv(&eng, sparse.as_mut(), &mut fg, &cart_path) {
                                        Ok((toks, ms, bytes)) => {
                                            let _ = fg_prefill(
                                                &eng,
                                                sparse.as_mut(),
                                                &mut fg,
                                                &close,
                                                false,
                                                false,
                                                cfg.temp,
                                            );
                                            let _ = evt_tx
                                                .send(WorkerEvent::Telemetry(fg.telemetry.clone()));
                                            let _ = evt_tx.send(WorkerEvent::IkvMounted {
                                                rel_path,
                                                tokens: toks,
                                                stitch_ms: ms,
                                                disk_bytes: bytes,
                                                from_tool: false,
                                            });
                                        }
                                        Err(e) => {
                                            let _ = evt_tx.send(WorkerEvent::Error(e));
                                        }
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            let _ = evt_tx.send(WorkerEvent::Error(e));
                        }
                    }
                }
                WorkerCmd::UserMessage { text } => {
                    emit_status(ShadowWorkerStatus::PausedGpuActive);
                    if sparse.is_none() {
                        fg.ensure_restored(&eng);
                    }
                    let t_turn = Instant::now();
                    if let Err(e) =
                        ensure_system_initialized(&eng, sparse.as_mut(), &tk, &cfg, &mut fg)
                    {
                        let _ = evt_tx.send(WorkerEvent::Error(e));
                        continue;
                    }
                    let u_str = format!("<|message_user|><|content_text|>{text}<|end_message|>");
                    let mut u_toks = Vec::new();
                    if fg.needs_close_model {
                        u_toks.extend(tk.encode("<|end_message|><|content_model_end_sampling|>", true));
                        fg.needs_close_model = false;
                    }
                    u_toks.extend(tk.encode(&u_str, true));
                    match fg_prefill(&eng, sparse.as_mut(), &mut fg, &u_toks, false, true, cfg.temp)
                    {
                        Ok(Some(first)) => {
                            let ttft_ms = t_turn.elapsed().as_secs_f64() * 1e3;
                            let _ = evt_tx.send(WorkerEvent::Telemetry(fg.telemetry.clone()));
                            fg_generate(
                                &eng,
                                sparse.as_mut(),
                                &tk,
                                &cfg,
                                &mut fg,
                                first,
                                ttft_ms,
                                &cancel_gen,
                                &evt_tx,
                            );
                        }
                        Ok(None) => {}
                        Err(e) => {
                            let _ = evt_tx.send(WorkerEvent::Error(e));
                        }
                    }
                }
                WorkerCmd::ToolResultsBatch { items } => {
                    emit_status(ShadowWorkerStatus::PausedGpuActive);
                    if sparse.is_none() {
                        fg.ensure_restored(&eng);
                    }
                    let t_turn = Instant::now();
                    if let Err(e) =
                        ensure_system_initialized(&eng, sparse.as_mut(), &tk, &cfg, &mut fg)
                    {
                        let _ = evt_tx.send(WorkerEvent::Error(e));
                        continue;
                    }

                    // Emit Inkling-native `<|message_tool|>{fn}<|content_text|>{body}<|end_message|>`
                    // messages, coalesced into one prefill pass (only splitting around live `.ikv`
                    // stitches!).
                    let mut pending_toks: Vec<u32> = Vec::new();
                    if fg.needs_close_model {
                        pending_toks.extend(
                            tk.encode("<|end_message|><|content_model_end_sampling|>", true),
                        );
                        fg.needs_close_model = false;
                    }

                    let mut failed = false;
                    for item in items {
                        match item {
                            ToolResultItem::Text { tool, target: _, body } => {
                                let content_tok = if tool == "parse_error" {
                                    "<|content_tool_error|>"
                                } else {
                                    "<|content_text|>"
                                };
                                let head = format!("<|message_tool|>{tool}{content_tok}");
                                pending_toks.extend(tk.encode(&head, true));
                                pending_toks.extend(tk.encode(&body, false));
                                pending_toks.extend(tk.encode("<|end_message|>", true));
                            }
                            ToolResultItem::MountIkv {
                                tool,
                                rel_path,
                                ikv_path,
                            } => {
                                let head = format!("<|message_tool|>{tool}<|content_text|>");
                                pending_toks.extend(tk.encode(&head, true));
                                if let Err(e) = fg_prefill(
                                    &eng,
                                    sparse.as_mut(),
                                    &mut fg,
                                    &pending_toks,
                                    false,
                                    false,
                                    cfg.temp,
                                ) {
                                    let _ = evt_tx.send(WorkerEvent::Error(e));
                                    failed = true;
                                    break;
                                }
                                pending_toks.clear();

                                match fg_stitch_ikv(&eng, sparse.as_mut(), &mut fg, &ikv_path) {
                                    Ok((toks, ms, bytes)) => {
                                        let _ = evt_tx.send(WorkerEvent::IkvMounted {
                                            rel_path: rel_path.clone(),
                                            tokens: toks,
                                            stitch_ms: ms,
                                            disk_bytes: bytes,
                                            from_tool: true,
                                        });
                                    }
                                    Err(e) => {
                                        let fallback = format!("(mount error: {e})");
                                        pending_toks.extend(tk.encode(&fallback, false));
                                    }
                                }
                                pending_toks.extend(tk.encode("<|end_message|>", true));
                            }
                        }
                    }
                    if failed {
                        continue;
                    }

                    match fg_prefill(
                        &eng,
                        sparse.as_mut(),
                        &mut fg,
                        &pending_toks,
                        false,
                        true,
                        cfg.temp,
                    ) {
                        Ok(Some(first)) => {
                            let ttft_ms = t_turn.elapsed().as_secs_f64() * 1e3;
                            let _ = evt_tx.send(WorkerEvent::Telemetry(fg.telemetry.clone()));
                            fg_generate(
                                &eng,
                                sparse.as_mut(),
                                &tk,
                                &cfg,
                                &mut fg,
                                first,
                                ttft_ms,
                                &cancel_gen,
                                &evt_tx,
                            );
                        }
                        Ok(None) => {}
                        Err(e) => {
                            let _ = evt_tx.send(WorkerEvent::Error(e));
                        }
                    }
                }
            }
        }

        if handled_cmd {
            // Clear `fg_urgent` only after draining every queued foreground command.
            fg_urgent.store(false, Ordering::Release);
            continue;
        }

        // ---------------------------------------------------------------------
        // Priority 2: Cooperative Preemptible Idle-Time Shadow Compilation
        // ---------------------------------------------------------------------
        if cfg.no_shadow {
            emit_status(ShadowWorkerStatus::Disabled);
            match cmd_rx.recv_timeout(Duration::from_millis(80)) {
                Ok(cmd) => {
                    pending_cmd = Some(cmd);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => return,
            }
            continue;
        }

        // Check for next queued/stale workspace file while foreground is idle
        let next_target = shadow.lock().ok().and_then(|mut s| s.pop_next_compile());
        let Some(entry) = next_target else {
            force_pack_burst = false;
            // Queue drained: immediately restore fg KV so backup RAM is freed & next turn has 0 ms restore!
            fg.ensure_restored(&eng);
            emit_status(ShadowWorkerStatus::Idle);
            match cmd_rx.recv_timeout(Duration::from_millis(60)) {
                Ok(cmd) => {
                    pending_cmd = Some(cmd);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => return,
            }
            continue;
        };

        // Ensure foreground KV is safely backed up within the 512 MiB / 16K tok cap before touching GPU!
        // In `Kv256k-Sparse` mode, the foreground conversation lives inside `Kv256kPool`'s own GPU
        // buffers — completely isolated from `eng`, so ZERO backup RAM and ZERO 16K cap apply!
        if sparse.is_none() && fg.pos > 0 && fg.backup.is_none() {
            match FgKvBackup::capture(&eng, fg.pos) {
                Some(bk) => {
                    fg.backup = Some(bk);
                }
                None => {
                    // Active foreground context exceeds backup RAM cap -> NEVER clobber fg KV!
                    if let Ok(mut s) = shadow.lock() {
                        s.mark_requeued(&entry.rel_path, entry.status == ShadowState::Stale);
                    }
                    emit_status(ShadowWorkerStatus::PausedCtxCap { fg_pos: fg.pos });
                    std::thread::sleep(Duration::from_millis(120));
                    continue;
                }
            }
        }

        let was_stale = entry.status == ShadowState::Stale;
        let abs_path = shadow
            .lock()
            .map(|s| s.workdir().join(&entry.rel_path))
            .unwrap_or_else(|_| PathBuf::from(&entry.rel_path));
        let shadow_dir = shadow
            .lock()
            .map(|s| s.shadow_dir().to_path_buf())
            .unwrap_or_else(|_| PathBuf::from(".shadow-ikv"));

        let Some((text, size, mtime_secs, content_hash)) =
            read_indexable_file(&abs_path, &entry.rel_path)
        else {
            if let Ok(mut s) = shadow.lock() {
                let _ = s.mark_deleted(&entry.rel_path);
            }
            continue;
        };

        let doc_text = format_file_document(&entry.rel_path, &text);
        let file_toks = tk.encode(&doc_text, false);
        drop(doc_text);

        if file_toks.is_empty() {
            if let Ok(mut s) = shadow.lock() {
                let _ = s.mark_error(&entry.rel_path, "empty tokens".to_string());
            }
            continue;
        }
        if file_toks.len() + 64 > eng.max_ctx {
            if let Ok(mut s) = shadow.lock() {
                let _ = s.mark_error(
                    &entry.rel_path,
                    format!("{} tok > ctx {}", file_toks.len(), eng.max_ctx),
                );
            }
            continue;
        }

        let ikv_filename = format!("{content_hash:016x}.ikv");
        let out_path = shadow_dir.join(&ikv_filename);
        let out_path_str = out_path.to_string_lossy().to_string();

        if let Ok(mut s) = shadow.lock() {
            s.mark_compiling(&entry.rel_path, 0, file_toks.len());
        }
        emit_status(ShadowWorkerStatus::Packing {
            rel_path: entry.rel_path.clone(),
            done_tok: 0,
            total_tok: file_toks.len(),
        });

        let t_pack = Instant::now();
        let rel_for_cb = entry.rel_path.clone();
        let shadow_cb = Arc::clone(&shadow);
        let evt_cb = evt_tx.clone();
        let outcome = pack_tokens_to_ikv_preemptible(
            &eng,
            &tk,
            &file_toks,
            &entry.rel_path,
            content_hash,
            &out_path_str,
            kv_format,
            true,
            IDLE_PACK_CHUNK_TOKS,
            &fg_urgent,
            |done, total| {
                if let Ok(mut s) = shadow_cb.lock() {
                    s.mark_compiling(&rel_for_cb, done, total);
                }
                let _ = evt_cb.send(WorkerEvent::ShadowStatus(ShadowWorkerStatus::Packing {
                    rel_path: rel_for_cb.clone(),
                    done_tok: done,
                    total_tok: total,
                }));
            },
        );

        if sparse.is_some() {
            // Release transient dense KV scratch used by idle packer immediately!
            eng.shrink_kv();
        }

        match outcome {
            Ok(PackOutcome::Preempted) => {
                if let Ok(mut s) = shadow.lock() {
                    s.mark_requeued(&entry.rel_path, was_stale);
                }
                emit_status(ShadowWorkerStatus::PausedGpuActive);
                // Loop immediately so foreground command runs in < 200 ms!
            }
            Ok(PackOutcome::Done(metrics)) => {
                if let Ok(mut s) = shadow.lock() {
                    let _ = s.mark_fresh(
                        &entry.rel_path,
                        content_hash,
                        size,
                        mtime_secs,
                        ikv_filename,
                        metrics.n_tokens,
                        metrics.ikv_file_bytes,
                    );
                }
                let _ = evt_tx.send(WorkerEvent::ShadowFilePacked {
                    rel_path: entry.rel_path,
                    tokens: metrics.n_tokens,
                    disk_bytes: metrics.ikv_file_bytes,
                    ms: t_pack.elapsed().as_secs_f64() * 1e3,
                });
                if !force_pack_burst {
                    // Yield briefly between files so UI stays ultra-smooth
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
            Err(e) => {
                if let Ok(mut s) = shadow.lock() {
                    let _ = s.mark_error(&entry.rel_path, e);
                }
            }
        }
    }
}

/// On-demand foreground compile for `/mount <path>` when the cartridge isn't fresh yet.
#[allow(clippy::too_many_arguments)]
fn compile_single_file_foreground(
    eng: &Engine,
    is_sparse: bool,
    tk: &Tokenizer,
    fg: &mut FgState,
    shadow: &Arc<Mutex<ShadowStore>>,
    rel_path: &str,
    abs_path: &PathBuf,
    kv_format: u32,
    evt_tx: &Sender<WorkerEvent>,
) -> Result<PathBuf, String> {
    let (text, size, mtime_secs, content_hash) = read_indexable_file(abs_path, rel_path)
        .ok_or_else(|| format!("cannot index {rel_path} (missing, empty, binary, or > 512 KiB)"))?;
    let doc_text = format_file_document(rel_path, &text);
    let file_toks = tk.encode(&doc_text, false);
    if file_toks.is_empty() || file_toks.len() + 64 > eng.max_ctx {
        return Err(format!(
            "{rel_path} ({} tok) does not fit in transient pack ctx {}",
            file_toks.len(),
            eng.max_ctx
        ));
    }

    // Back up foreground KV if non-empty in dense mode; sparse mode lives in isolated Kv256kPool!
    let mut temp_backup = None;
    if !is_sparse && fg.pos > 0 {
        temp_backup = Some(
            FgKvBackup::capture(eng, fg.pos).ok_or_else(|| {
                format!(
                    "active context ({} tok) exceeds 512 MiB backup cap; /clear or pre-pack first",
                    fg.pos
                )
            })?,
        );
    }

    let shadow_dir = shadow
        .lock()
        .map(|s| s.shadow_dir().to_path_buf())
        .unwrap_or_else(|_| PathBuf::from(".shadow-ikv"));
    let ikv_filename = format!("{content_hash:016x}.ikv");
    let out_path = shadow_dir.join(&ikv_filename);
    let out_path_str = out_path.to_string_lossy().to_string();

    let _ = evt_tx.send(WorkerEvent::Info(format!(
        "compiling {rel_path} ({} tok) -> .shadow-ikv/{ikv_filename}...",
        file_toks.len()
    )));
    let res = ikv::pack_tokens_to_ikv(
        eng,
        tk,
        &file_toks,
        rel_path,
        content_hash,
        &out_path_str,
        kv_format,
        true,
    );

    if let Some(bk) = temp_backup {
        bk.restore(eng);
    } else if is_sparse {
        eng.shrink_kv();
    }

    let metrics = res?;
    if let Ok(mut s) = shadow.lock() {
        let _ = s.mark_fresh(
            rel_path,
            content_hash,
            size,
            mtime_secs,
            ikv_filename,
            metrics.n_tokens,
            metrics.ikv_file_bytes,
        );
    }
    Ok(out_path)
}

#[cfg(test)]
impl WorkerHandle {
    /// Headless stub for CPU-only unit tests (never spawns the GPU worker thread).
    pub(crate) fn stub() -> Self {
        let (cmd_tx, _cmd_rx) = mpsc::channel::<WorkerCmd>();
        let (_evt_tx, evt_rx) = mpsc::channel::<WorkerEvent>();
        Self {
            cmd_tx,
            evt_rx,
            fg_urgent: Arc::new(AtomicBool::new(false)),
            cancel_gen: Arc::new(AtomicBool::new(false)),
            join: None,
        }
    }
}
