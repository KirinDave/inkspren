//! Ephemeral suffix probe rollback (`ProbeScratch`, RAII `ProbeGuard`) and canonical
//! dynamic `Choice` suffix rendering / exact marker token locator.
//!
//! Used by both `POST /v1/streams/{id}/probe` and `inkspren dump-hidden` `choice_probes`
//! extraction so offline extraction and online serving share identical tokenization,
//! marker offsets, and bit-exact D2D state rollback.

use crate::cache::pager::wht::RECENT_ROWS;
use crate::cache::{DedicatedBuffer, Encoding};
use crate::model::{NCH, N_SLOT};
use crate::{CacheError, Engine, Result};
use inkspren_core::Tokenizer;
use std::io;

// Read only by the stream handler of `serve`.
#[cfg_attr(not(feature = "serve"), allow(dead_code))]
pub(crate) const MAX_PROBE_TOKENS_DENSE: usize = 512;
pub(crate) const MAX_PROBE_TOKENS_WHT: usize = 128;

const CS_WORDS: usize = N_SLOT * NCH * 3;
const MARK_STR: &str = "[MARK]";
const EVAL_STR: &str = "[EVAL]";

/// Reusable device-side snapshot buffers owned lazily by `Engine` (never allocated per stream).
pub(crate) struct ProbeScratch {
    cs: DedicatedBuffer<f32>,
    swa: DedicatedBuffer<u16>,
    full_recent: Option<DedicatedBuffer<u16>>,
    swa_heads: usize,
    full_heads: usize,
    cap_swa_rows: usize,
    cap_full_rows: usize,
    encoding: Encoding,
}

impl ProbeScratch {
    pub(crate) fn swa_words(swa_heads: usize, rows: usize, encoding: Encoding) -> usize {
        swa_heads * rows * encoding.vector_words()
    }

    pub(crate) fn full_words(full_heads: usize, rows: usize, encoding: Encoding) -> usize {
        full_heads * rows * encoding.vector_words()
    }

    fn ensure(
        slot: &mut Option<Self>,
        engine: &Engine,
        encoding: Encoding,
        swa_heads: usize,
        need_swa_rows: usize,
        full_heads: usize,
        need_full_rows: usize,
    ) -> Result<Self> {
        let stream = &engine.device.stream;
        let existing = slot.take();
        match existing {
            Some(mut s)
                if s.encoding == encoding
                    && s.swa_heads == swa_heads
                    && s.full_heads == full_heads =>
            {
                if need_swa_rows > s.cap_swa_rows {
                    stream.synchronize()?;
                    let words = Self::swa_words(swa_heads, need_swa_rows, encoding);
                    let next = DedicatedBuffer::allocate_words(stream, words)?
                        .ok_or(CacheError::AllocationFailed {
                            buffer: "probe scratch SWA",
                        })?;
                    let old = std::mem::replace(&mut s.swa, next);
                    old.retire()?;
                    s.cap_swa_rows = need_swa_rows;
                }
                if need_full_rows > s.cap_full_rows {
                    stream.synchronize()?;
                    let words = Self::full_words(full_heads, need_full_rows, encoding);
                    let next = DedicatedBuffer::allocate_words(stream, words)?
                        .ok_or(CacheError::AllocationFailed {
                            buffer: "probe scratch full recent",
                        })?;
                    if let Some(old) = s.full_recent.replace(next) {
                        old.retire()?;
                    }
                    s.cap_full_rows = need_full_rows;
                }
                Ok(s)
            }
            other => {
                if let Some(old) = other {
                    stream.synchronize()?;
                    drop(old);
                }
                let cs = DedicatedBuffer::allocate_words(stream, CS_WORDS)?
                    .ok_or(CacheError::AllocationFailed {
                        buffer: "probe scratch conv state",
                    })?;
                let swa_rows = need_swa_rows.max(1);
                let swa = DedicatedBuffer::allocate_words(
                    stream,
                    Self::swa_words(swa_heads, swa_rows, encoding),
                )?
                .ok_or(CacheError::AllocationFailed {
                    buffer: "probe scratch SWA",
                })?;
                let (full_recent, cap_full_rows) = if need_full_rows > 0 {
                    let buf = DedicatedBuffer::allocate_words(
                        stream,
                        Self::full_words(full_heads, need_full_rows, encoding),
                    )?
                    .ok_or(CacheError::AllocationFailed {
                        buffer: "probe scratch full recent",
                    })?;
                    (Some(buf), need_full_rows)
                } else {
                    (None, 0)
                };
                Ok(Self {
                    cs,
                    swa,
                    full_recent,
                    swa_heads,
                    full_heads,
                    cap_swa_rows: swa_rows,
                    cap_full_rows,
                    encoding,
                })
            }
        }
    }
}

/// RAII D2D snapshot/restore guard for running an ephemeral batched suffix probe
/// `[start_pos .. start_pos + probe_len)` over a live KV state without mutating
/// committed history (`cs`, SWA modulo ring, and WHT hybrid `full_recent` ring).
pub(crate) struct ProbeGuard<'a> {
    engine: &'a mut Engine,
    scratch: Option<ProbeScratch>,
    start_pos: usize,
    swa_heads: usize,
    swa_cap: usize,
    k_swa: usize,
    full_heads: usize,
    full_cap: usize,
    k_full: usize,
    vector_words: usize,
    restored: bool,
    #[cfg(test)]
    skip_restore_for_test: bool,
}

impl<'a> ProbeGuard<'a> {
    /// Prepare room, flush any pending WHT pages at `start_pos`, snapshot `cs` +
    /// overwritten ring slices on-device, and arm probe-readonly / WHT-pause guards.
    pub(crate) fn enter(
        engine: &'a mut Engine,
        start_pos: usize,
        probe_len: usize,
    ) -> Result<Self> {
        if probe_len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "ephemeral probe length must be >= 1",
            )
            .into());
        }
        let end = start_pos.checked_add(probe_len).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "probe position overflow")
        })?;
        engine.check_position(end)?;

        let encoding = engine.cache.encoding();
        let is_wht_hybrid = if let Some(pager) = engine.pager.as_mut() {
            let overhead = pager.allocated_workspace().0;
            let Some(pool) = pager.wht.as_mut() else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "ephemeral probe is only supported in dense or WHT hybrid KV modes",
                )
                .into());
            };
            if pool.recent.is_none() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "ephemeral probe requires WHT hybrid recent ring mode",
                )
                .into());
            }
            if probe_len > MAX_PROBE_TOKENS_WHT {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "WHT hybrid ephemeral probe length {probe_len} exceeds cap {MAX_PROBE_TOKENS_WHT}"
                    ),
                )
                .into());
            }
            // Lossless pre-probe flush: seal only already-committed history <= start_pos - 1023
            // so `visit.rows == far_pages(start_pos) * PAGE_ROWS` and `end - visit.rows <= 1278 <= 1280`.
            for slot in 0..N_SLOT {
                if engine.cache.is_full(slot) {
                    let (k, v, cap) = engine.cache.slot(slot);
                    pool.import_until(
                        &engine.device,
                        overhead,
                        slot,
                        [k as usize, v as usize, cap as usize],
                        start_pos,
                        encoding,
                        false,
                    )?;
                    let visit_rows = pool.visits[slot].rows;
                    if end.saturating_sub(visit_rows) > RECENT_ROWS {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!(
                                "WHT hybrid probe span {} exceeds recent ring capacity {RECENT_ROWS}",
                                end.saturating_sub(visit_rows)
                            ),
                        )
                        .into());
                    }
                }
            }
            engine.cache.reserve_swa(end, &mut engine.device)?;
            true
        } else {
            let fit = engine.cache.reserve_dense(
                end,
                engine.position_limit(),
                &mut engine.device,
                engine.pager_policy.contiguous_cap,
                Engine::pager_workspace(engine.prefill_width, encoding),
                false,
            )?;
            if !fit {
                return Err(CacheError::DeviceBudgetExceeded {
                    required: end,
                    remaining: engine.cache.capacities_now()[1],
                }
                .into());
            }
            false
        };

        engine.reserve_token_tape(end)?;

        let caps = engine.cache.capacities_now();
        let swa_cap = caps[0];
        let full_cap = caps[1];
        let swa_heads = engine.cache.family_heads(0);
        let full_heads = engine.cache.family_heads(1);
        let k_swa = probe_len.min(swa_cap);
        let k_full = if is_wht_hybrid {
            probe_len.min(full_cap)
        } else {
            0
        };
        let vector_words = encoding.vector_words();

        let mut scratch_slot = engine.probe_scratch.take();
        let mut scratch = match ProbeScratch::ensure(
            &mut scratch_slot,
            engine,
            encoding,
            swa_heads,
            k_swa,
            full_heads,
            k_full,
        ) {
            Ok(s) => s,
            Err(err) => {
                engine.probe_scratch = scratch_slot;
                return Err(err);
            }
        };

        // Snapshot cs + overwritten ring slices before launching any probe compute.
        let snap_res = (|| -> Result<()> {
            engine.device.save_cs_into(scratch.cs.buffer_mut())?;
            engine.device.snapshot_swa_ring(
                scratch.swa.buffer_mut(),
                swa_heads,
                swa_cap,
                start_pos,
                k_swa,
                vector_words,
                false,
            )?;
            if k_full > 0 {
                let full_buf = scratch
                    .full_recent
                    .as_mut()
                    .expect("WHT hybrid probe scratch allocated")
                    .buffer_mut();
                engine.device.snapshot_full_ring(
                    full_buf,
                    full_heads,
                    full_cap,
                    start_pos,
                    k_full,
                    vector_words,
                    false,
                )?;
            }
            Ok(())
        })();
        if let Err(err) = snap_res {
            engine.probe_scratch = Some(scratch);
            return Err(err);
        }

        engine.pause_wht_import = is_wht_hybrid;
        engine.device.probe_readonly = true;

        Ok(Self {
            engine,
            scratch: Some(scratch),
            start_pos,
            swa_heads,
            swa_cap,
            k_swa,
            full_heads,
            full_cap,
            k_full,
            vector_words,
            restored: false,
            #[cfg(test)]
            skip_restore_for_test: false,
        })
    }

    pub(crate) fn engine(&mut self) -> &mut Engine {
        self.engine
    }

    #[cfg(test)]
    pub(crate) fn set_skip_restore_for_test(&mut self, skip: bool) {
        self.skip_restore_for_test = skip;
    }

    fn restore_buffers(&mut self, synchronize: bool) -> Result<()> {
        #[cfg(test)]
        if self.skip_restore_for_test {
            if synchronize {
                self.engine.device.stream.synchronize()?;
            }
            return Ok(());
        }

        let Some(scratch) = self.scratch.as_mut() else {
            return Ok(());
        };
        self.engine.device.snapshot_swa_ring(
            scratch.swa.buffer_mut(),
            self.swa_heads,
            self.swa_cap,
            self.start_pos,
            self.k_swa,
            self.vector_words,
            true,
        )?;
        if self.k_full > 0 {
            let full_buf = scratch
                .full_recent
                .as_mut()
                .expect("WHT hybrid probe scratch allocated")
                .buffer_mut();
            self.engine.device.snapshot_full_ring(
                full_buf,
                self.full_heads,
                self.full_cap,
                self.start_pos,
                self.k_full,
                self.vector_words,
                true,
            )?;
        }
        self.engine.device.restore_cs_from(scratch.cs.buffer())?;
        if synchronize {
            self.engine.device.stream.synchronize()?;
        }
        Ok(())
    }

    /// Restore `swa`, `full_recent` (if WHT hybrid), and `cs` back to `start_pos` while
    /// keeping `ProbeScratch` borrowed and `probe_readonly` / `pause_wht_import` armed,
    /// allowing a subsequent ephemeral pass (e.g. reversed option order for `symmetric: true`)
    /// to run under the same guard without re-snapshotting or re-flushing WHT pages.
    pub(crate) fn restore_between_passes(&mut self) -> Result<()> {
        self.restore_buffers(false)
    }

    fn restore_inner(&mut self) -> Result<()> {
        self.engine.pause_wht_import = false;
        self.engine.device.probe_readonly = false;
        self.restore_buffers(true)
    }

    /// Restore `swa`, `full_recent` (if WHT hybrid), and `cs`, synchronize the GPU stream,
    /// and return `ProbeScratch` to `Engine`. Any error here means the caller must mark
    /// the stream poisoned.
    pub(crate) fn commit_restore(mut self) -> Result<()> {
        let res = self.restore_inner();
        self.restored = true;
        if let Some(scratch) = self.scratch.take() {
            self.engine.probe_scratch = Some(scratch);
        }
        res
    }
}

impl Drop for ProbeGuard<'_> {
    fn drop(&mut self) {
        if !self.restored {
            if let Err(err) = self.restore_inner() {
                eprintln!("[probe-guard] best-effort rollback failed during drop: {err}");
            }
            self.restored = true;
        }
        if let Some(scratch) = self.scratch.take() {
            self.engine.probe_scratch = Some(scratch);
        }
    }
}

/// Tokenized ephemeral dynamic-choice suffix with exact relative `[MARK]` and `[EVAL]` offsets.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct TokenizedChoiceSuffix {
    pub suffix_text: String,
    pub tokens: Vec<u32>,
    pub mark_offsets: Vec<usize>,
    pub eval_offset: usize,
}

/// Render a dynamic choice suffix using the canonical default marker template:
/// `"\n[DECIDE]\nQ: {question}\n"`, `"({idx}) {text} [MARK]\n"` (`idx = 1..=K`), `"[EVAL]"`.
pub(crate) fn render_choice_suffix(question: &str, options: &[String]) -> io::Result<String> {
    render_choice_suffix_with_template(
        question,
        options,
        &crate::decision_head::SuffixTemplate::default(),
    )
}

/// Render a dynamic choice suffix using an explicit `SuffixTemplate` (`header`, `option_line`, `footer`).
pub(crate) fn render_choice_suffix_with_template(
    question: &str,
    options: &[String],
    tmpl: &crate::decision_head::SuffixTemplate,
) -> io::Result<String> {
    if question.trim().is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "choice question must not be empty",
        ));
    }
    if !(2..=8).contains(&options.len()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("dynamic choice requires 2..=8 options, got {}", options.len()),
        ));
    }
    let mut out = tmpl.header.replace("{question}", question);
    for (idx, opt) in options.iter().enumerate() {
        if opt.trim().is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("choice option {} must not be empty", idx + 1),
            ));
        }
        let line = tmpl
            .option_line
            .replace("{idx}", &(idx + 1).to_string())
            .replace("{text}", opt);
        out.push_str(&line);
    }
    out.push_str(&tmpl.footer);
    Ok(out)
}

/// Tokenize a rendered dynamic-choice suffix (`parse_special = false`) and locate the exact
/// relative token offset of the last token of every `[MARK]` and of `[EVAL]`.
pub(crate) fn tokenize_choice_suffix(
    suffix_text: &str,
    expected_options: Option<usize>,
    tk: &Tokenizer,
) -> io::Result<TokenizedChoiceSuffix> {
    let tokens = tk.encode(suffix_text, false);
    tokenize_choice_suffix_with_lens(suffix_text, tokens, expected_options, |id| {
        tk.decode_bytes(id).len()
    })
}

pub(crate) fn tokenize_choice_suffix_with_lens(
    suffix_text: &str,
    tokens: Vec<u32>,
    expected_options: Option<usize>,
    mut token_byte_len: impl FnMut(u32) -> usize,
) -> io::Result<TokenizedChoiceSuffix> {
    if tokens.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "choice suffix tokenized to zero tokens",
        ));
    }
    let mark_ends: Vec<usize> = suffix_text
        .match_indices(MARK_STR)
        .map(|(start, _)| start + MARK_STR.len())
        .collect();
    if !(2..=8).contains(&mark_ends.len()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "choice suffix must contain 2..=8 `{MARK_STR}` markers, found {}",
                mark_ends.len()
            ),
        ));
    }
    if let Some(exp) = expected_options {
        if mark_ends.len() != exp {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "choice suffix contains {} `{MARK_STR}` markers, expected {exp}",
                    mark_ends.len()
                ),
            ));
        }
    }
    let eval_start = suffix_text.rfind(EVAL_STR).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("choice suffix missing `{EVAL_STR}` footer marker"),
        )
    })?;
    let eval_end = eval_start + EVAL_STR.len();
    if eval_start < *mark_ends.last().unwrap() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("`{EVAL_STR}` marker must appear after all `{MARK_STR}` markers"),
        ));
    }

    let mut cum_ends = Vec::with_capacity(tokens.len());
    let mut acc = 0usize;
    for &id in &tokens {
        acc += token_byte_len(id);
        cum_ends.push(acc);
    }

    let find_offset = |byte_end: usize| -> io::Result<usize> {
        let idx = cum_ends.partition_point(|&c| c < byte_end);
        if idx < tokens.len() {
            Ok(idx)
        } else {
            Ok(tokens.len() - 1)
        }
    };

    let mut mark_offsets = Vec::with_capacity(mark_ends.len());
    for byte_end in mark_ends {
        mark_offsets.push(find_offset(byte_end)?);
    }
    let eval_offset = find_offset(eval_end)?;

    Ok(TokenizedChoiceSuffix {
        suffix_text: suffix_text.to_string(),
        tokens,
        mark_offsets,
        eval_offset,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_canonical_choice_suffix_template() {
        let s = render_choice_suffix(
            "Which option next?",
            &["Option A".into(), "Option B".into(), "Option C".into()],
        )
        .unwrap();
        assert_eq!(
            s,
            "\n[DECIDE]\nQ: Which option next?\n(1) Option A [MARK]\n(2) Option B [MARK]\n(3) Option C [MARK]\n[EVAL]"
        );
        assert!(render_choice_suffix("", &["A".into(), "B".into()]).is_err());
        assert!(render_choice_suffix("Q?", &["OnlyOne".into()]).is_err());
        assert!(render_choice_suffix("Q?", &vec!["X".into(); 9]).is_err());
    }

    #[test]
    fn locates_exact_last_token_of_mark_and_eval_across_merged_and_split_tokens() {
        let s = render_choice_suffix("Pick one", &["Alpha".into(), "Beta".into()]).unwrap();
        // Split string into realistic BPE pieces including merged `]\n` and split `[` / `MARK` / `]`.
        let pieces: Vec<&str> = vec![
            "\n[DECIDE]\nQ: Pick one\n",
            "(1) Alpha ",
            "[",
            "MARK",
            "]\n",
            "(2) Beta ",
            "[MARK",
            "]\n",
            "[",
            "EVAL]",
        ];
        assert_eq!(pieces.concat(), s);
        let tokens: Vec<u32> = (0..pieces.len() as u32).collect();
        let tok = tokenize_choice_suffix_with_lens(&s, tokens, Some(2), |id| {
            pieces[id as usize].len()
        })
        .unwrap();
        // First `[MARK]` ends inside piece 4 (`"]\n"`), second inside piece 7 (`"]\n"`), `[EVAL]` inside piece 9 (`"EVAL]"`).
        assert_eq!(tok.mark_offsets, vec![4, 7]);
        assert_eq!(tok.eval_offset, 9);
    }

    #[test]
    fn rejects_missing_eval_or_wrong_mark_count() {
        let s = "\n[DECIDE]\nQ: Q\n(1) A [MARK]\n(2) B [MARK]\n";
        let err = tokenize_choice_suffix_with_lens(s, vec![1, 2], Some(2), |_| s.len() / 2)
            .unwrap_err();
        assert!(err.to_string().contains("[EVAL]"));

        let s2 = "\n[DECIDE]\nQ: Q\n(1) A [MARK]\n[EVAL]";
        let err2 = tokenize_choice_suffix_with_lens(s2, vec![1, 2], None, |_| s2.len() / 2)
            .unwrap_err();
        assert!(err2.to_string().contains("2..=8"));
    }

    #[test]
    fn scratch_byte_formulas_match_spec() {
        assert_eq!(CS_WORDS * size_of::<f32>(), 3_833_856);
        assert_eq!(ProbeScratch::swa_words(640, 64, Encoding::Kv8) * 2, 5 * 1024 * 1024);
        assert_eq!(ProbeScratch::swa_words(640, 64, Encoding::Fp16) * 2, 10 * 1024 * 1024);
        assert_eq!(ProbeScratch::full_words(128, 128, Encoding::Kv8) * 2, 2 * 1024 * 1024);
        assert_eq!(ProbeScratch::full_words(128, 128, Encoding::Fp16) * 2, 4 * 1024 * 1024);
    }
}

#[cfg(all(test, feature = "rocm", feature = "iq3"))]
mod gpu_tests {
    use super::*;
    use crate::hidden_tap::HiddenTap;
    use crate::schedule::prefill::PrefillPolicy;
    use crate::{reload, Guidance, Profile, SessionKind};
    use inkspren_core::{HiddenDtype, HiddenTapSet};

    fn det_tokens(seed: u32, len: usize, n_vocab: usize) -> Vec<u32> {
        let mut x = seed.wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A;
        let bound = (n_vocab.saturating_sub(256)).max(256) as u32;
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                128 + (x % bound)
            })
            .collect()
    }

    fn decode_f32_row(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn prefill_and_capture_last(
        engine: &mut Engine,
        pos: usize,
        tokens: &[u32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let end = pos + tokens.len();
        let mut tap = HiddenTap::new(
            HiddenTapSet {
                fout: true,
                loop2: false,
                loop3: false,
            },
            HiddenDtype::F32,
            vec![end - 1],
        );
        engine.reserve(end)?;
        if engine.try_wide_prefill(end, tokens.len(), true)? {
            let res = engine.prefill_span(
                pos,
                tokens,
                true,
                None::<&fn() -> bool>,
                None,
                &[],
                Some(&mut tap),
            );
            let cleanup = engine.device.finish_wide_prefill(engine.arena, res.is_ok());
            res?;
            cleanup?;
        } else {
            engine.prefill_span(
                pos,
                tokens,
                true,
                None::<&fn() -> bool>,
                None,
                &[],
                Some(&mut tap),
            )?;
        }
        tap.verify_complete()?;
        let h = decode_f32_row(tap.fout_slice(end - 1).expect("captured fout"));
        let logits = engine.logits()?;
        Ok((h, logits))
    }

    fn run_dense_regimes(encoding: Encoding) -> std::result::Result<(), Box<dyn std::error::Error>> {
        let path = std::env::var("INK_TEST_MODEL")?;
        // Load with Profile::Fast so append(A) and probe(Q) exercise the real production batched
        // WMMA prefill path, while append(B) uses deterministic PrefillPolicy::Reference (avoiding
        // routed_gu.hip:430 atomicAdd thread-order scatter across the two B continuations).
        let mut engine = Engine::load_encoded(
            &path,
            4096,
            0,
            SessionKind::Command,
            Guidance::Hidden,
            Profile::Fast,
            reload::Placement::Untracked,
            encoding,
        )?;
        let n_vocab = engine.model.n_vocab;

        // 4 positive regimes: unwrapped, wrap-crossing, deep-wrapped contiguous, deep-wrapped split wrap.
        let regimes: &[(&str, usize, usize, usize)] = &[
            ("unwrapped", 128, 64, 32),
            ("wrap_crossing", 1000, 64, 32),
            ("deep_wrapped_contiguous", 1200, 96, 48),
            ("deep_wrapped_split", 2000, 96, 48),
        ];

        for &(label, a_len, q_len, b_len) in regimes {
            let tok_a = det_tokens(100 + a_len as u32, a_len, n_vocab);
            let tok_q = det_tokens(200 + q_len as u32, q_len, n_vocab);
            let tok_b = det_tokens(300 + b_len as u32, b_len, n_vocab);
            let total = a_len + b_len;

            // 1) Prefix A once (Fast WMMA) -> capture exact seed at |A|.
            engine.prefill = PrefillPolicy::Fast;
            engine.reset()?;
            let mut tap_a = HiddenTap::new(HiddenTapSet::default(), HiddenDtype::F32, vec![]);
            engine.prefill_with_hidden_tap(0, &tok_a, &mut tap_a)?;
            let seed = engine.device.capture_prefix_state(&engine.cache, a_len)?;

            // 2) Reference continuation: append(B) directly from seed.
            engine.prefill = PrefillPolicy::Reference;
            let (h_ref, logits_ref) = prefill_and_capture_last(&mut engine, a_len, &tok_b)?;
            let snap_ref = engine.device.capture_prefix_state(&engine.cache, total)?;

            // 3) Probed continuation: restore seed -> Fast WMMA probe(Q) inside ProbeGuard ->
            //    verify post-restore bit-exactness against seed -> append(B).
            engine.device.restore_prefix_state(&engine.cache, &seed)?;
            engine.prefill = PrefillPolicy::Fast;
            let mut q_tap = HiddenTap::new(
                HiddenTapSet {
                    fout: true,
                    loop2: false,
                    loop3: false,
                },
                HiddenDtype::F32,
                vec![a_len + q_len - 1],
            );
            let mut guard = ProbeGuard::enter(&mut engine, a_len, q_len)?;
            guard
                .engine()
                .prefill_with_hidden_tap(a_len, &tok_q, &mut q_tap)?;
            q_tap.verify_complete()?;
            guard.commit_restore()?;

            let snap_restored = engine.device.capture_prefix_state(&engine.cache, a_len)?;
            assert!(
                snap_restored.exact_words(&seed),
                "{encoding:?} {label}: post-restore mismatch ({})",
                snap_restored.diff_summary(&seed)
            );

            engine.prefill = PrefillPolicy::Reference;
            let (h_got, logits_got) = prefill_and_capture_last(&mut engine, a_len, &tok_b)?;
            let snap_got = engine.device.capture_prefix_state(&engine.cache, total)?;

            let h_diff = h_got
                .iter()
                .zip(&h_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                snap_got.exact_words(&snap_ref),
                "{encoding:?} {label}: PrefixState::exact_words mismatch ({}) h_max_diff={h_diff:.3e}",
                snap_got.diff_summary(&snap_ref)
            );
            assert!(
                h_got
                    .iter()
                    .zip(&h_ref)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{encoding:?} {label}: hidden state f32 bits diverged"
            );
            assert!(
                logits_got
                    .iter()
                    .zip(&logits_ref)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{encoding:?} {label}: logits f32 bits diverged"
            );
            eprintln!(
                "[probe-bitexact] encoding={encoding:?} regime={label} |A|={a_len} |Q|={q_len} |B|={b_len} EXACT=PASS"
            );
        }

        // Negative control at |A|=1200, |Q|=64, |B|=32 with restore bypassed MUST fail.
        {
            let (a_len, q_len, b_len) = (1200usize, 64usize, 32usize);
            let tok_a = det_tokens(910, a_len, n_vocab);
            let tok_q = det_tokens(920, q_len, n_vocab);
            let tok_b = det_tokens(930, b_len, n_vocab);
            let total = a_len + b_len;

            engine.prefill = PrefillPolicy::Fast;
            engine.reset()?;
            let mut tap_a = HiddenTap::new(HiddenTapSet::default(), HiddenDtype::F32, vec![]);
            engine.prefill_with_hidden_tap(0, &tok_a, &mut tap_a)?;
            let seed = engine.device.capture_prefix_state(&engine.cache, a_len)?;

            engine.prefill = PrefillPolicy::Reference;
            let (h_ref, _) = prefill_and_capture_last(&mut engine, a_len, &tok_b)?;
            let snap_ref = engine.device.capture_prefix_state(&engine.cache, total)?;

            engine.device.restore_prefix_state(&engine.cache, &seed)?;
            engine.prefill = PrefillPolicy::Fast;
            let mut q_tap = HiddenTap::new(HiddenTapSet::default(), HiddenDtype::F32, vec![]);
            let mut guard = ProbeGuard::enter(&mut engine, a_len, q_len)?;
            guard.set_skip_restore_for_test(true);
            guard
                .engine()
                .prefill_with_hidden_tap(a_len, &tok_q, &mut q_tap)?;
            guard.commit_restore()?;

            engine.prefill = PrefillPolicy::Reference;
            let (h_got, _) = prefill_and_capture_last(&mut engine, a_len, &tok_b)?;
            let snap_got = engine.device.capture_prefix_state(&engine.cache, total)?;

            let max_diff = h_got
                .iter()
                .zip(&h_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                !snap_got.exact_words(&snap_ref),
                "{encoding:?} negative control unexpectedly matched exact_words"
            );
            assert!(
                max_diff > 1e-4,
                "{encoding:?} negative control hidden diff {max_diff} <= 1e-4"
            );
            eprintln!(
                "[probe-bitexact] encoding={encoding:?} regime=negative_control max_abs_diff={max_diff:.3e} DIVERGED=PASS"
            );
        }

        Ok(())
    }

    #[test]
    #[ignore = "requires ROCm/CUDA GPU and INK_TEST_MODEL"]
    fn probe_guard_bit_exact_fp16_3_regimes_and_negative_control(
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        run_dense_regimes(Encoding::Fp16)
    }

    #[test]
    #[ignore = "requires ROCm/CUDA GPU and INK_TEST_MODEL"]
    fn probe_guard_bit_exact_kv8_3_regimes_and_negative_control(
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        run_dense_regimes(Encoding::Kv8)
    }

    #[test]
    #[ignore = "requires ROCm/CUDA GPU and INK_TEST_MODEL"]
    fn probe_guard_bit_exact_wht_hybrid_kv8() -> std::result::Result<(), Box<dyn std::error::Error>>
    {
        let path = std::env::var("INK_TEST_MODEL")?;
        let mut engine = Engine::load_encoded(
            &path,
            4096,
            0,
            SessionKind::Command,
            Guidance::Hidden,
            Profile::Fast,
            reload::Placement::Untracked,
            Encoding::Kv8,
        )?;
        let n_vocab = engine.model.n_vocab;

        // Prefill 1400 tokens dense, migrate to WHT hybrid (RECENT_ROWS=1280), then append 200 more.
        let (a_len, b_len) = (1600usize, 32usize);
        let tok_a = det_tokens(710, a_len, n_vocab);
        let tok_b = det_tokens(730, b_len, n_vocab);

        // Use PrefillPolicy::Reference for append(A) & append(B) so both WHT runs are 100% deterministic,
        // and PrefillPolicy::Fast for probe(Q) to exercise real WMMA probe execution under WHT hybrid.
        // To keep test fast while still bit-exact, compare against a fresh snapshot of the WHT recent ring + SWA + cs.
        engine.prefill = PrefillPolicy::Fast;
        engine.reset()?;
        let mut tap_a = HiddenTap::new(HiddenTapSet::default(), HiddenDtype::F32, vec![]);
        engine.prefill_with_hidden_tap(0, &tok_a[..1400], &mut tap_a)?;
        engine.migrate_sparse(1400)?;
        engine.prefill_with_hidden_tap(1400, &tok_a[1400..], &mut tap_a)?;
        assert!(
            engine
                .pager
                .as_ref()
                .and_then(|p| p.wht.as_ref())
                .and_then(|w| w.recent.as_ref())
                .is_some(),
            "expected WHT hybrid recent ring to be active after {a_len} tokens"
        );
        // Lossless flush at a_len so both baseline and probed continuations start from identical WHT state.
        if let Some(pager) = engine.pager.as_mut() {
            let overhead = pager.allocated_workspace().0;
            if let Some(pool) = pager.wht.as_mut() {
                let enc = engine.cache.encoding();
                for slot in 0..N_SLOT {
                    if engine.cache.is_full(slot) {
                        let (k, v, cap) = engine.cache.slot(slot);
                        pool.import_until(
                            &engine.device,
                            overhead,
                            slot,
                            [k as usize, v as usize, cap as usize],
                            a_len,
                            enc,
                            false,
                        )?;
                    }
                }
            }
        }
        // Snapshot SWA, full recent ring (RECENT_ROWS=1280), cs, and toks at a_len.
        let seed_shape = engine
            .device
            .prefix_shape_at(&engine.cache, a_len, RECENT_ROWS);
        let seed = engine.device.capture_prefix_at(&engine.cache, seed_shape)?;

        // Verify > 128 is rejected cleanly in WHT hybrid mode.
        assert!(
            ProbeGuard::enter(&mut engine, a_len, MAX_PROBE_TOKENS_WHT + 1).is_err(),
            "WHT hybrid must reject M > 128"
        );

        // Reference B continuation (deterministic PrefillPolicy::Reference).
        // First capture baseline pages (import_until may seal additional pages during B, so test Q=64 and Q=128
        // BEFORE running B so WHT pool pages stay at a_len, then compare probed B against ref B? Wait:
        // running probe(Q) -> commit_restore() MUST leave WHT pool + seed 100% bit-exact, so running probe(64)
        // and probe(128) right on the live WHT engine and verifying `capture_prefix_at == seed` + `pages == before`,
        // followed by comparing B after probe(128) against B on an identically seeded engine is airtight!).
        for &q_len in &[64usize, 128usize] {
            let tok_q = det_tokens(720 + q_len as u32, q_len, n_vocab);
            let mut q_tap = HiddenTap::new(
                HiddenTapSet {
                    fout: true,
                    loop2: false,
                    loop3: false,
                },
                HiddenDtype::F32,
                vec![a_len + q_len - 1],
            );
            engine.prefill = PrefillPolicy::Fast;
            let mut guard = ProbeGuard::enter(&mut engine, a_len, q_len)?;
            let pages_before: Vec<(usize, usize)> = {
                let eng = guard.engine();
                let pool = eng.pager.as_ref().unwrap().wht.as_ref().unwrap();
                (0..N_SLOT)
                    .filter(|&s| eng.cache.is_full(s))
                    .map(|s| (pool.visits[s].rows, pool.visits[s].pages.len()))
                    .collect()
            };
            guard
                .engine()
                .prefill_with_hidden_tap(a_len, &tok_q, &mut q_tap)?;
            q_tap.verify_complete()?;
            let pages_after: Vec<(usize, usize)> = {
                let eng = guard.engine();
                let pool = eng.pager.as_ref().unwrap().wht.as_ref().unwrap();
                (0..N_SLOT)
                    .filter(|&s| eng.cache.is_full(s))
                    .map(|s| (pool.visits[s].rows, pool.visits[s].pages.len()))
                    .collect()
            };
            assert_eq!(
                pages_before, pages_after,
                "WHT pool pages mutated during paused probe |Q|={q_len}"
            );
            guard.commit_restore()?;

            let after = engine.device.capture_prefix_at(&engine.cache, seed_shape)?;
            assert!(
                after.exact_words(&seed),
                "WHT hybrid |Q|={q_len}: post-restore PrefixState mismatch ({})",
                after.diff_summary(&seed)
            );
            eprintln!(
                "[probe-bitexact] encoding=WhtHybridKv8 |A|={a_len} |Q|={q_len} |B|={b_len} pages={:?} POST_RESTORE_EXACT=PASS",
                pages_after[0]
            );
        }

        // Finally verify deterministic B continuation succeeds cleanly after WHT probes and matches
        // a second deterministic B continuation from the restored seed.
        engine.prefill = PrefillPolicy::Reference;
        let (h_after_probe, logits_after_probe) =
            prefill_and_capture_last(&mut engine, a_len, &tok_b)?;
        // Note: B (32 tokens) at a_len=1600 does NOT cross a new 128-row far_page boundary (far_pages(1600)==4, far_pages(1632)==4),
        // so restoring seed gives the exact same WHT pool + recent ring for an independent B run!
        engine.device.restore_prefix_state(&engine.cache, &seed)?;
        let (h_ref, logits_ref) = prefill_and_capture_last(&mut engine, a_len, &tok_b)?;
        assert!(
            h_after_probe
                .iter()
                .zip(&h_ref)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "WHT hybrid: post-probe B hidden state f32 bits diverged"
        );
        assert!(
            logits_after_probe
                .iter()
                .zip(&logits_ref)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "WHT hybrid: post-probe B logits f32 bits diverged"
        );
        eprintln!(
            "[probe-bitexact] encoding=WhtHybridKv8 |A|={a_len} |Q|=64,128 |B|={b_len} CONTINUATION_EXACT=PASS"
        );
        Ok(())
    }
}
