use super::device::{PrefixState, PREFIX_BUDGET};
use super::prompt_prefix::{boundary, strict_match};
use super::{InferenceSession, Result, Sampler, Session, Stats};
use crate::guidance::Guidance;
use std::collections::VecDeque;
use std::time::Instant;

const MAX_CHECKPOINTS: usize = 2;

fn starts_chat(pos: usize, pending: Option<u32>) -> bool {
    pos == 0 && pending.is_none()
}

struct Checkpoint<S> {
    tokens: Box<[u32]>,
    guidance: Guidance,
    state: S,
    bytes: usize,
}

struct Checkpoints<S>(VecDeque<Checkpoint<S>>);

impl<S> Checkpoints<S> {
    fn longest(
        &self,
        tokens: &[u32],
        guidance: Guidance,
        fits: impl Fn(&S) -> bool,
    ) -> Option<usize> {
        self.0
            .iter()
            .enumerate()
            .filter(|(_, image)| {
                image.guidance == guidance
                    && strict_match(&image.tokens, tokens)
                    && fits(&image.state)
            })
            .max_by_key(|(_, image)| image.tokens.len())
            .map(|(index, _)| index)
    }

    fn bytes(&self) -> usize {
        self.0.iter().map(|image| image.bytes).sum()
    }

    fn capture_boundary(&mut self, restored: bool, choose: impl Fn(usize) -> usize) -> usize {
        if choose(PREFIX_BUDGET) == 0 {
            return 0;
        }
        loop {
            if self.0.len() < MAX_CHECKPOINTS {
                let end = choose(PREFIX_BUDGET - self.bytes());
                if end != 0 {
                    return end;
                }
            }
            // An automatic hit never displaces its source to store a longer image.
            if restored || self.0.pop_front().is_none() {
                return 0;
            }
        }
    }
}

pub(super) struct LocalChat<'a> {
    session: Session<'a>,
    checkpoints: Checkpoints<PrefixState>,
}

impl<'a> LocalChat<'a> {
    pub(super) fn new(session: Session<'a>) -> Self {
        Self {
            session,
            checkpoints: Checkpoints(VecDeque::new()),
        }
    }

    fn first(&mut self, tokens: &[u32], greedy: bool) -> Result<Option<u32>> {
        let started = Instant::now();
        let engine = &mut *self.session.engine;
        engine.reserve(tokens.len())?;
        if !engine.dense_covers(tokens.len()) {
            return self.session.prefill(tokens, greedy);
        }
        let guidance = engine.guidance();
        let hit = self.checkpoints.longest(tokens, guidance, |state| {
            engine.device.prefix_state_fits(&engine.cache, state)
        });
        let restored = if let Some(index) = hit {
            #[cfg(feature = "rocm-iq3")]
            engine.bypass_drafting("restored target-only chat prefix", false)?;
            let image = &self.checkpoints.0[index];
            engine
                .device
                .restore_prefix_state(&engine.cache, &image.state)?;
            image.tokens.len()
        } else {
            0
        };
        let mut start = restored;
        let end = self.checkpoints.capture_boundary(hit.is_some(), |budget| {
            boundary(tokens.len(), engine.prefill_width, budget as u64, |pos| {
                engine.device.prefix_state_bytes(&engine.cache, pos)
            })
        });
        let mut candidate = None;
        if end > start {
            engine.prefill_with_lease(start, &tokens[start..end], false, None::<&fn() -> bool>)?;
            let state = engine.device.capture_prefix_state(&engine.cache, end)?;
            let key = &tokens[..end];
            candidate = Some(Checkpoint {
                tokens: key.into(),
                guidance,
                bytes: state.bytes() + size_of_val(key),
                state,
            });
            start = end;
        }
        engine.prefill_with_lease(start, &tokens[start..], true, None::<&fn() -> bool>)?;
        let first = if greedy { Some(engine.next_token(tokens.len())?) } else { None };
        if let Some(index) = hit {
            let image = self.checkpoints.0.remove(index).unwrap();
            self.checkpoints.0.push_back(image);
        }
        if let Some(image) = candidate {
            self.checkpoints.0.push_back(image);
        }
        self.session
            .commit_prefill(tokens.len(), tokens.len() - restored, started);
        if restored != 0 || end != 0 {
            eprintln!("[inkspren] chat input prefix: logical={} processed={} restored={restored} saved={} ram_bytes={}",
                tokens.len(), tokens.len() - restored, if end > restored { end } else { 0 }, self.checkpoints.bytes());
        }
        Ok(first)
    }
}

impl InferenceSession for LocalChat<'_> {
    fn reset(&mut self) -> Result<()> {
        self.checkpoints.0.clear();
        self.session.reset()
    }

    fn chat_command(&mut self, line: &str) -> Result<bool> {
        if line.trim() != "/new" {
            return Ok(false);
        }
        self.session.reset()?;
        eprintln!("[new chat; input checkpoints retained]");
        Ok(true)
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
    fn prepare(&mut self, tokens: usize) -> Result<()> {
        self.session.prepare(tokens)
    }

    fn prefill(&mut self, tokens: &[u32], greedy: bool) -> Result<Option<u32>> {
        if starts_chat(self.session.pos, self.session.pending) {
            self.first(tokens, greedy)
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
    ) -> Result<()> {
        self.session.generate(first, max, sampler, on_token)
    }

    fn stats(&self) -> Stats {
        self.session.stats()
    }
    fn memory_note(&self, bench: bool) -> String {
        self.session.memory_note(bench)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(tokens: &[u32], bytes: usize, guidance: Guidance, state: u32) -> Checkpoint<u32> {
        Checkpoint {
            tokens: tokens.into(),
            guidance,
            state,
            bytes,
        }
    }

    #[test]
    fn longest_compatible_image_requires_a_full_prefix_and_suffix() {
        let mut keys = Checkpoints(VecDeque::from([
            image(&[1, 2], 32, Guidance::Hidden, 4),
            image(&[1, 2, 3], 40, Guidance::Hidden, 8),
        ]));
        let target = &[1, 2, 3, 9];
        assert_eq!(keys.longest(target, Guidance::Hidden, |_| true), Some(1));
        assert_eq!(
            keys.longest(target, Guidance::Hidden, |shape| *shape == 4),
            Some(0)
        );
        assert_eq!(keys.longest(target, Guidance::Off, |_| true), None);
        assert_eq!(
            keys.longest(&[1, 2, 8, 9], Guidance::Hidden, |_| true),
            Some(0)
        );
        assert_eq!(keys.longest(&[2, 3, 9], Guidance::Hidden, |_| true), None);
        assert_eq!(keys.longest(&[1, 2], Guidance::Hidden, |_| true), None);
        keys.0.clear();
        assert_eq!(keys.longest(target, Guidance::Hidden, |_| true), None);
    }

    #[test]
    fn hit_preserves_source_under_pressure_while_cold_seed_can_replace_oldest() {
        let mut keys = Checkpoints(VecDeque::from([
            image(&[1, 2], PREFIX_BUDGET / 2, Guidance::Hidden, 4),
            image(&[1, 2, 3], PREFIX_BUDGET / 2, Guidance::Hidden, 8),
        ]));
        let choose = |available| {
            if available >= PREFIX_BUDGET / 2 {
                512
            } else {
                0
            }
        };
        assert_eq!(keys.capture_boundary(false, |_| 0), 0);
        assert_eq!(keys.0.len(), 2);
        assert_eq!(keys.capture_boundary(true, choose), 0);
        assert_eq!(keys.bytes(), PREFIX_BUDGET);
        assert_eq!(keys.capture_boundary(false, choose), 512);
        assert_eq!(keys.0.len(), 1);
        assert_eq!(keys.0[0].state, 8);
    }

    #[test]
    fn append_never_looks_up_or_captures_a_fresh_prompt_checkpoint() {
        assert!(starts_chat(0, None));
        assert!(!starts_chat(0, Some(17)));
        assert!(!starts_chat(512, Some(17)));
        assert!(!starts_chat(512, None));
    }
}
