#[cfg(test)]
use crate::device::PREFIX_BUDGET;
use crate::device::within_prefix_budget;
use crate::{InferenceSession, Result, Sampler, Session, SessionSnapshot, Stats, BASE_PREFILL_WIDTH, N_SLOT};
use inkspren_core::guidance::Guidance;
use std::time::Instant;

// The private slot is local to this model and backend; its checkpoint also
// carries the guidance mode that produced its KV and convolution state.
type Layout = [(u32, u32, u32); N_SLOT];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PrefixOutcome {
    NotAttempted,
    Hit,
    Empty,
    TokenMismatch,
    ShapeMismatch,
    ModeMismatch,
    TooShort,
    OverBudget,
}

struct Checkpoint<S> {
    tokens: Box<[u32]>,
    layout: Layout,
    mode: Guidance,
    patch_key: u64,
    state: S,
}

struct Slot<S>(Option<Checkpoint<S>>);

impl<S> Slot<S> {
    fn lookup(
        &self,
        prefix: &[u32],
        layout: &Layout,
        fits: impl FnOnce(&S) -> bool,
    ) -> PrefixOutcome {
        match &self.0 {
            None => PrefixOutcome::Empty,
            Some(entry) if entry.tokens.as_ref() != prefix => PrefixOutcome::TokenMismatch,
            Some(entry) if &entry.layout != layout || !fits(&entry.state) => {
                PrefixOutcome::ShapeMismatch
            }
            Some(_) => PrefixOutcome::Hit,
        }
    }

    fn evict_other_mode(&mut self, mode: Guidance, patch_key: u64) -> bool {
        if self
            .0
            .as_ref()
            .is_some_and(|entry| entry.mode != mode || entry.patch_key != patch_key)
        {
            self.clear();
            return true;
        }
        false
    }

    fn clear(&mut self) {
        self.0 = None;
    }

    fn replace<T>(
        &mut self,
        prefix: &[u32],
        layout: Layout,
        mode: Guidance,
        patch_key: u64,
        build: impl FnOnce() -> Result<(T, S)>,
    ) -> Result<T> {
        self.clear();
        let (result, state) = build()?;
        self.0 = Some(Checkpoint {
            tokens: prefix.into(),
            layout,
            mode,
            patch_key,
            state,
        });
        Ok(result)
    }
}

fn split_prompt(tokens: &[u32], prefix_tokens: usize) -> Option<(&[u32], &[u32])> {
    (tokens.len() > prefix_tokens).then(|| tokens.split_at(prefix_tokens))
}

pub(crate) struct PrivateChat<'a> {
    pub(crate) session: Session<'a>,
    prefix_tokens: usize,
    slot: Slot<SessionSnapshot>,
    outcome: PrefixOutcome,
}

impl<'a> PrivateChat<'a> {
    pub(crate) fn new(session: Session<'a>, prefix_tokens: usize) -> Result<Self> {
        if prefix_tokens == 0
            || !prefix_tokens.is_multiple_of(BASE_PREFILL_WIDTH)
            || prefix_tokens >= session.engine.position_limit()
        {
            return Err(crate::ScheduleError::InvalidPrefixReuseGranularity {
                multiple: BASE_PREFILL_WIDTH,
            }
            .into());
        }
        Ok(Self {
            session,
            prefix_tokens,
            slot: Slot(None),
            outcome: PrefixOutcome::NotAttempted,
        })
    }

    #[cfg(test)]
    pub(crate) fn prefix_outcome(&self) -> PrefixOutcome {
        self.outcome
    }

    pub(crate) fn checkpoint_bytes(&self) -> Option<usize> {
        let entry = self.slot.0.as_ref()?;
        Some(entry.state.bytes() + size_of_val(entry.tokens.as_ref()))
    }

    fn prefill_first(&mut self, tokens: &[u32], greedy: bool) -> Result<Option<u32>> {
        let patch_key = self.session.engine.device.patch_cache_key();
        if self
            .slot
            .evict_other_mode(self.session.engine.guidance(), patch_key)
        {
            self.outcome = PrefixOutcome::ModeMismatch;
            self.session.reset()?;
            return Ok(self.session.prefill(tokens, greedy)?);
        }
        let started = Instant::now();
        let Some((prefix, suffix)) = split_prompt(tokens, self.prefix_tokens) else {
            self.outcome = PrefixOutcome::TooShort;
            return Ok(self.session.prefill(tokens, greedy)?);
        };
        let session = &mut self.session;
        // Reserve for the whole prompt before inspecting the layout. Neither a
        // lookup nor a restore may resize the working cache to a past layout.
        session.engine.reserve(tokens.len())?;
        if !session.engine.can_snapshot_prefix(tokens.len()) {
            self.outcome = PrefixOutcome::ShapeMismatch;
            self.slot.clear();
            return Ok(session.prefill(tokens, greedy)?);
        }
        let layout = std::array::from_fn(|slot| session.engine.cache.slot(slot));
        self.outcome = self.slot.lookup(prefix, &layout, |state| {
            session.engine.snapshot_fits(state)
        });
        let first = if self.outcome == PrefixOutcome::Hit {
            let entry = self.slot.0.as_ref().expect("hit requires an entry");
            session
                .engine
                .restore_session_snapshot(&entry.state, "restored target-only private prefix")?;
            Self::prefill_and_read(session, prefix.len(), suffix, greedy)?
        } else if !within_prefix_budget(
            prefix.len(),
            session.engine.estimated_snapshot_bytes(prefix.len()),
        ) {
            self.outcome = PrefixOutcome::OverBudget;
            self.slot.clear();
            Self::prefill_and_read(session, 0, tokens, greedy)?
        } else {
            self.slot
                .replace(prefix, layout, session.engine.guidance(), patch_key, || {
                    session.prefill_range(0, prefix, false, None::<&fn() -> bool>)?;
                    let state = session.engine.capture_session_snapshot(prefix.len())?;
                    let first = Self::prefill_and_read(session, prefix.len(), suffix, greedy)?;
                    // A failed suffix or final readback drops the staged state.
                    // Ctrl-C terminates the owner; there is no in-process CLI cancellation.
                    Ok((first, state))
                })?
        };
        session.commit_prefill(tokens.len(), tokens.len(), started);
        Ok(first)
    }

    fn prefill_and_read(
        session: &mut Session<'_>,
        pos: usize,
        tokens: &[u32],
        greedy: bool,
    ) -> Result<Option<u32>> {
        session.prefill_range(pos, tokens, true, None::<&fn() -> bool>)?;
        Ok(if greedy { Some(session.engine.next_token(pos + tokens.len())?) } else { None })
    }
}

impl InferenceSession for PrivateChat<'_> {
    fn reset(&mut self) -> inkspren_core::Result<()> {
        self.slot.clear();
        self.rewind_prefix()
    }

    fn rewind_prefix(&mut self) -> inkspren_core::Result<()> {
        self.outcome = PrefixOutcome::NotAttempted;
        self.session.reset()
    }

    fn ctx_left(&self) -> usize {
        self.session.ctx_left()
    }

    fn position(&self) -> usize {
        self.session.position()
    }

    fn context_cap(&self) -> Option<usize> {
        self.session.context_cap()
    }

    fn softcap(&self) -> f32 {
        self.session.softcap()
    }

    fn prepare(&mut self, tokens: usize) -> inkspren_core::Result<()> {
        self.session.prepare(tokens)
    }

    fn prefill(&mut self, tokens: &[u32], greedy: bool) -> inkspren_core::Result<Option<u32>> {
        self.outcome = PrefixOutcome::NotAttempted;
        if self.session.pos == 0 && self.session.pending.is_none() {
            Ok(self.prefill_first(tokens, greedy)?)
        } else {
            self.session.prefill(tokens, greedy)
        }
    }

    fn generate(
        &mut self,
        first: Option<u32>,
        max: usize,
        sampler: &mut Sampler,
        on_token: impl FnMut(u32) -> bool,
    ) -> inkspren_core::Result<()> {
        self.session.generate(first, max, sampler, on_token)
    }

    fn stats(&self) -> Stats {
        self.session.stats()
    }

    fn memory_note(&self, bench: bool) -> String {
        let mut note = self.session.memory_note(bench);
        if let Some(bytes) = self.checkpoint_bytes() {
            note.push_str(&format!(
                " | private checkpoint {:.1} MiB",
                bytes as f64 / 1048576.0
            ));
        }
        note
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    const LAYOUT: Layout = [(0, 0, 64); N_SLOT];

    #[test]
    fn checkpoint_budget_counts_key_and_state_and_rejects_overflow() {
        let key_len = 1024;
        let key_bytes = key_len * size_of::<u32>();
        assert!(within_prefix_budget(key_len, PREFIX_BUDGET - key_bytes));
        assert!(!within_prefix_budget(
            key_len,
            PREFIX_BUDGET - key_bytes + 1
        ));
        assert!(!within_prefix_budget(usize::MAX, 0));
        assert!(!within_prefix_budget(key_len, usize::MAX));
    }

    #[test]
    fn exact_prefix_and_layout_are_required_but_suffix_can_change() -> Result<()> {
        let mut slot = Slot(None);
        assert_eq!(split_prompt(&[1, 2], 3), None);
        assert_eq!(split_prompt(&[1, 2, 3], 3), None);
        let (prefix, _) = split_prompt(&[1, 2, 3, 4], 3).unwrap();
        slot.replace(prefix, LAYOUT, Guidance::Off, 0, || Ok(((), 64)))?;
        let (prefix, suffix) = split_prompt(&[1, 2, 3, 5, 6], 3).unwrap();
        assert_eq!(suffix, &[5, 6]);
        assert_eq!(
            slot.lookup(prefix, &LAYOUT, |n| *n == 64),
            PrefixOutcome::Hit
        );
        assert_eq!(
            slot.lookup(prefix, &LAYOUT, |n| *n == 128),
            PrefixOutcome::ShapeMismatch
        );
        let mut changed_layout = LAYOUT;
        changed_layout[0].1 = 1;
        assert_eq!(
            slot.lookup(prefix, &changed_layout, |_| true),
            PrefixOutcome::ShapeMismatch
        );
        assert_eq!(
            slot.lookup(&[1, 3, 2], &LAYOUT, |_| true),
            PrefixOutcome::TokenMismatch
        );
        Ok(())
    }

    #[test]
    fn checkpoint_mode_match_preserves_state_and_mismatch_evicts_it() -> Result<()> {
        for (saved, target) in [
            (Guidance::Off, Guidance::Hidden),
            (Guidance::Hidden, Guidance::Off),
        ] {
            let mut slot = Slot(None);
            slot.replace(&[1, 2], LAYOUT, saved, 0x1234, || Ok(((), 64)))?;
            assert!(!slot.evict_other_mode(saved, 0x1234));
            assert_eq!(
                slot.lookup(&[1, 2], &LAYOUT, |state| *state == 64),
                PrefixOutcome::Hit
            );
            assert!(slot.evict_other_mode(target, 0x1234));
            assert_eq!(
                slot.lookup(&[1, 2], &LAYOUT, |_| panic!(
                    "evicted state must not be inspected"
                )),
                PrefixOutcome::Empty
            );
            assert!(!slot.evict_other_mode(target, 0x1234));
            slot.replace(&[1, 2], LAYOUT, saved, 0x1234, || Ok(((), 64)))?;
            assert!(slot.evict_other_mode(saved, 0x9999));
        }
        Ok(())
    }

    #[test]
    fn checkpoint_is_evicted_before_replacing_and_not_published_on_error() -> Result<()> {
        struct State<'a>(&'a Cell<usize>);
        impl Drop for State<'_> {
            fn drop(&mut self) {
                self.0.set(self.0.get() - 1);
            }
        }
        let live = Cell::new(0);
        let allocate = || {
            assert_eq!(live.get(), 0);
            live.set(1);
            State(&live)
        };
        let mut slot = Slot(None);
        let other = Slot::<State<'_>>(None);
        slot.replace(&[1], LAYOUT, Guidance::Off, 0, || Ok(((), allocate())))?;
        assert_eq!(other.lookup(&[1], &LAYOUT, |_| true), PrefixOutcome::Empty);
        let failed: Result<()> = slot.replace(&[2], LAYOUT, Guidance::Off, 0, || {
            let _pending = allocate();
            Err(crate::ScheduleError::InterruptedBeforeSuffix.into())
        });
        assert!(failed.is_err());
        assert_eq!(slot.lookup(&[2], &LAYOUT, |_| true), PrefixOutcome::Empty);
        assert_eq!(live.get(), 0);
        slot.replace(&[2], LAYOUT, Guidance::Off, 0, || Ok(((), allocate())))?;
        slot.clear();
        assert_eq!(slot.lookup(&[2], &LAYOUT, |_| true), PrefixOutcome::Empty);
        assert_eq!(live.get(), 0);
        slot.replace(&[2], LAYOUT, Guidance::Off, 0, || Ok(((), allocate())))?;
        drop(slot);
        assert_eq!(live.get(), 0);
        Ok(())
    }
}

#[cfg(test)]
mod mode_tests {
    use crate::{Engine, SessionKind, Tokenizer};
    use super::*;

    const CONTEXT: usize = 256;
    const PREFIX: usize = 16;
    const LENGTHS: [usize; 3] = [34, PREFIX, 9];

    #[derive(PartialEq, Eq)]
    struct Prediction {
        first: u32,
        logits: Vec<u32>,
    }

    fn prediction(session: &Session<'_>, first: u32) -> Result<Prediction> {
        let logits = session.engine.logits()?;
        assert!(logits.iter().all(|word| word.is_finite()));
        Ok(Prediction {
            first,
            logits: logits.into_iter().map(f32::to_bits).collect(),
        })
    }

    fn stale_checkpoint(
        chat: &mut PrivateChat<'_>,
        source: &[u32],
        matching_prefix: &[u32],
    ) -> Result<()> {
        chat.reset()?;
        chat.prefill(source, true)?;
        assert_eq!(chat.prefix_outcome(), PrefixOutcome::Empty);
        let entry = chat
            .slot
            .0
            .as_mut()
            .expect("stale fixture captured a prefix");
        assert_ne!(entry.tokens.as_ref(), matching_prefix);
        entry.tokens.copy_from_slice(matching_prefix);
        assert!(chat.session.engine.snapshot_fits(&entry.state));
        Ok(())
    }

    fn exercise(mode: Guidance, opposite: Guidance) -> std::result::Result<(), Box<dyn std::error::Error>> {
        let model = std::env::var("INK_TEST_MODEL")?;
        let mut engine = Engine::load(&model, CONTEXT, 0, SessionKind::PrivateChat, mode)?;
        let tk = Tokenizer::load(&engine.model.g);
        let input = tk.encode("<|message_user|><|content_text|>Remember the three stations: Larch Quay, Rowan Annex, Cedar Gate. Which station is listed in the middle? Return the name and nothing else.<|end_message|>", true);
        let full = &input[..LENGTHS[0]];
        let mut changed_suffix = full.to_vec();
        changed_suffix[PREFIX..].reverse();
        let mut stale = full.to_vec();
        stale[..PREFIX].reverse();
        assert_ne!(full, changed_suffix);
        let mut session = Session {
            engine: &mut engine,
            eos: tk.eos,
            pos: 0,
            pending: None,
            stats: Stats::default(),
        };
        let mut fresh = Vec::new();
        for prompt in LENGTHS
            .map(|length| &input[..length])
            .into_iter()
            .chain([changed_suffix.as_slice()])
        {
            session.reset()?;
            let first = session.prefill(prompt, true)?.expect("greedy first id");
            fresh.push(prediction(&session, first)?);
        }
        session.reset()?;
        let mut chat = PrivateChat::new(session, PREFIX)?;
        chat.prefill(full, true)?;
        assert_eq!(chat.prefix_outcome(), PrefixOutcome::Empty);
        chat.rewind_prefix()?;
        let first = chat.prefill(&changed_suffix, true)?.expect("greedy first id");
        assert_eq!(chat.prefix_outcome(), PrefixOutcome::Hit);
        assert!(
            prediction(&chat.session, first)? == fresh[3],
            "same-mode hit changed logits"
        );
        println!("{mode:?}: same-mode hit exact at context {CONTEXT}");

        // The key and layout match, but the retained numerical state was built from other tokens.
        stale_checkpoint(&mut chat, &stale, &full[..PREFIX])?;
        chat.rewind_prefix()?;
        let first = chat.prefill(full, true)?.expect("greedy first id");
        assert_eq!(chat.prefix_outcome(), PrefixOutcome::Hit);
        assert!(
            prediction(&chat.session, first)? != fresh[0],
            "stale restores must be distinguishable"
        );
        println!("{mode:?}: forced same-mode stale restore differs from fresh logits");

        for (index, length) in LENGTHS.into_iter().enumerate() {
            stale_checkpoint(&mut chat, &stale, &full[..PREFIX])?;
            // The other mode is metadata injection, not a foreign engine's KV snapshot.
            chat.slot.0.as_mut().unwrap().mode = opposite;
            if index == 0 {
                let prior = chat.position();
                chat.session.pending = Some(tk.eos);
                chat.prefill(&input[..2], true)?;
                assert_eq!(chat.prefix_outcome(), PrefixOutcome::NotAttempted);
                assert_eq!(chat.position(), prior + 3);
                assert_eq!(chat.slot.0.as_ref().unwrap().mode, opposite);
                chat.session.pending = Some(tk.eos);
            }
            chat.rewind_prefix()?;
            assert_eq!(chat.position(), 0);
            let first = chat.prefill(&input[..length], true)?.expect("greedy first id");
            assert_eq!(chat.prefix_outcome(), PrefixOutcome::ModeMismatch);
            assert!(chat.slot.0.is_none());
            assert!(chat.session.pending.is_none());
            assert_eq!(chat.position(), length);
            assert_eq!(chat.stats().prompt_tokens, length);
            assert!(
                prediction(&chat.session, first)? == fresh[index],
                "mismatch replay changed logits at input length {length}"
            );
            println!("{opposite:?} tag -> {mode:?}, prompt={length}: stale state evicted and full replay exact");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a guarded gfx1201 GPU and INK_TEST_MODEL; run after GPU handoff"]
    fn private_chat_hidden_tag_cannot_restore_into_off() -> std::result::Result<(), Box<dyn std::error::Error>> {
        exercise(Guidance::Off, Guidance::Hidden)
    }

    #[test]
    #[ignore = "requires a guarded gfx1201 GPU and INK_TEST_MODEL; run after GPU handoff"]
    fn private_chat_off_tag_cannot_restore_into_hidden() -> std::result::Result<(), Box<dyn std::error::Error>> {
        exercise(Guidance::Hidden, Guidance::Off)
    }
}
