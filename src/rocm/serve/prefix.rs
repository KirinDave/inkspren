use crate::guidance::Guidance;
use crate::serve::prefix::PrefixScope;
use std::time::{Duration, Instant};

#[cfg(test)]
use super::super::device::PREFIX_BUDGET;
use super::super::{
    device::{within_prefix_budget, PrefixState},
    Result, Session,
};

const MIN_PREFIX: usize = 512;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Outcome {
    Anonymous,
    Empty,
    ScopeMismatch,
    TokenMismatch,
    ShapeMismatch,
    ModeMismatch,
    Hit,
}

impl Outcome {
    fn label(self) -> &'static str {
        match self {
            Self::Anonymous => "anonymous",
            Self::Empty => "empty",
            Self::ScopeMismatch => "scope_mismatch",
            Self::TokenMismatch => "token_mismatch",
            Self::ShapeMismatch => "shape_mismatch",
            Self::ModeMismatch => "mode_mismatch",
            Self::Hit => "hit",
        }
    }
}

struct Entry<K, S> {
    scope: K,
    tokens: Box<[u32]>,
    mode: Guidance,
    state: S,
}

fn lookup<K: Eq, S>(
    entry: Option<&Entry<K, S>>,
    scope: Option<&K>,
    tokens: &[u32],
    mode: Guidance,
    fits: impl FnOnce(&S) -> bool,
) -> Outcome {
    let Some(scope) = scope else {
        return Outcome::Anonymous;
    };
    let Some(entry) = entry else {
        return Outcome::Empty;
    };
    if scope != &entry.scope {
        return Outcome::ScopeMismatch;
    }
    if mode != entry.mode {
        return Outcome::ModeMismatch;
    }
    if tokens.len() <= entry.tokens.len() || !tokens.starts_with(&entry.tokens) {
        return Outcome::TokenMismatch;
    }
    if !fits(&entry.state) {
        return Outcome::ShapeMismatch;
    }
    Outcome::Hit
}

fn boundary(tokens: usize, width: usize, state_bytes: impl Fn(usize) -> usize) -> usize {
    // Search only complete native chunks and never consume the final prompt token.
    let mut high = tokens.saturating_sub(1) / width;
    let mut low = 0;
    while low < high {
        let mid = (low + high).div_ceil(2);
        let pos = mid * width;
        if within_prefix_budget(pos, state_bytes(pos)) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    let pos = low * width;
    if pos >= MIN_PREFIX {
        pos
    } else {
        0
    }
}

#[derive(Default)]
pub(super) struct Cache(Option<Entry<PrefixScope, PrefixState>>);

impl Cache {
    pub(super) fn prefill(
        &mut self,
        session: &mut Session<'_>,
        scope: Option<PrefixScope>,
        tokens: &[u32],
        cancelled: impl Fn() -> bool,
    ) -> Result<Option<u32>> {
        assert!(session.pos == 0 && session.pending.is_none());
        let started = Instant::now();
        if cancelled() {
            return Ok(None);
        }
        let before = session.engine.cache.full_cap();
        session.engine.reserve(tokens.len())?;
        if !session.engine.dense_covers(tokens.len()) {
            let first = session.prefill_inner(tokens, Some(cancelled))?;
            if first.is_some() {
                eprintln!("[inkling] Messages prefix: outcome=paged_cold logical={} processed={} prefill_ms={:.3}", tokens.len(),tokens.len(),started.elapsed().as_secs_f64()*1000.0);
            }
            return Ok(first);
        }
        let after = session.engine.cache.full_cap();
        let mode = session.engine.guidance();
        let outcome = lookup(self.0.as_ref(), scope.as_ref(), tokens, mode, |state| {
            session
                .engine
                .device
                .prefix_state_fits(&session.engine.cache, state)
        });
        let mut restore = Duration::ZERO;
        let reused = match outcome {
            Outcome::Hit => {
                let entry = self.0.as_ref().unwrap();
                let time = Instant::now();
                session
                    .engine
                    .device
                    .restore_prefix_state(&session.engine.cache, &entry.state)?;
                restore = time.elapsed();
                entry.tokens.len()
            }
            Outcome::TokenMismatch | Outcome::ShapeMismatch | Outcome::ModeMismatch => {
                self.0 = None;
                0
            }
            _ => 0,
        };
        let mut capture = Duration::ZERO;
        let mut candidate = None;
        let mut pos = reused;
        if let Some(scope) = scope {
            let end = boundary(tokens.len(), session.engine.prefill_width, |pos| {
                session
                    .engine
                    .device
                    .prefix_state_bytes(&session.engine.cache, pos)
            });
            if end > pos {
                if !session.prefill_range(pos, &tokens[pos..end], false, Some(&cancelled))?
                    || cancelled()
                {
                    return Ok(None);
                }
                let time = Instant::now();
                let state = session
                    .engine
                    .device
                    .capture_prefix_state(&session.engine.cache, end)?;
                capture = time.elapsed();
                candidate = Some(Entry {
                    scope,
                    tokens: tokens[..end].into(),
                    mode,
                    state,
                });
                pos = end;
            }
        }
        if !session.prefill_range(pos, &tokens[pos..], true, Some(&cancelled))? {
            return Ok(None);
        }
        let first = session.engine.next_token(tokens.len())?;
        if cancelled() {
            return Ok(None);
        }
        // The saved tape is canonical prompt only, after complete prefill and
        // before generation starts. A dropped candidate cannot replace a live entry.
        let snapshot = if let Some(candidate) = candidate {
            Some(&*self.0.insert(candidate))
        } else if reused != 0 {
            self.0.as_ref()
        } else {
            None
        };
        let bytes = snapshot.map_or(0, |entry| {
            entry.state.bytes() + size_of_val(entry.tokens.as_ref())
        });
        session.commit_prefill(tokens.len(), tokens.len(), started);
        eprintln!("[inkling] Messages prefix: outcome={} logical={} processed={} snapshot_bytes={bytes} capture_ms={:.3} restore_ms={:.3} full_cap_before={before} full_cap_after={after} prefill_ms={:.3}",
            outcome.label(), tokens.len(), tokens.len() - reused,
            capture.as_secs_f64() * 1000., restore.as_secs_f64() * 1000., started.elapsed().as_secs_f64() * 1000.);
        Ok(Some(first))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_boundary_leaves_suffix_and_counts_token_key() {
        assert_eq!(boundary(512, 16, |_| 0), 0);
        assert_eq!(boundary(513, 16, |_| 0), 512);
        assert_eq!(boundary(1024, 16, |_| 0), 1008);
        assert_eq!(boundary(4096, 16, |n| PREFIX_BUDGET - 4096 + n * 4), 512);
        assert_eq!(boundary(4096, 16, |_| PREFIX_BUDGET), 0);
    }

    #[test]
    fn only_own_slot_can_match_exact_ids_mode_and_shape() {
        let entry = Entry {
            scope: ("session", "conversation"),
            tokens: [1, 127, 13].into(),
            mode: Guidance::Hidden,
            state: (),
        };
        let own = Some(&entry.scope);
        let slot = Some(&entry);
        let mode = entry.mode;
        fn never(_: &()) -> bool {
            panic!("not allowed to inspect snapshot shape");
        }
        assert_eq!(
            lookup(slot, None, &[1, 127, 13, 4], mode, never),
            Outcome::Anonymous
        );
        assert_eq!(
            lookup(
                slot,
                Some(&("session", "other")),
                &[1, 127, 13, 4],
                mode,
                never
            ),
            Outcome::ScopeMismatch
        );
        assert_eq!(
            lookup(
                slot,
                Some(&("other", "conversation")),
                &[1, 127, 13, 4],
                mode,
                never
            ),
            Outcome::ScopeMismatch
        );
        assert_eq!(
            lookup(slot, own, &[1, 127, 13, 4], Guidance::Off, never),
            Outcome::ModeMismatch
        );
        assert_eq!(
            lookup(slot, own, &[1, 127, 13], mode, never),
            Outcome::TokenMismatch
        );
        assert_eq!(
            lookup(slot, own, &[1, 127, 14, 4], mode, never),
            Outcome::TokenMismatch
        );
        assert_eq!(
            lookup(slot, own, &[1, 127, 13, 4], mode, |_| false),
            Outcome::ShapeMismatch
        );
        assert_eq!(
            lookup(slot, own, &[1, 127, 13, 4], mode, |_| true),
            Outcome::Hit
        );
    }
}
