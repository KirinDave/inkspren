use super::parking::{Parking, Payload, Residence, Turn};
use crate::guidance::Guidance;
use crate::serve::parking::Limits;
use crate::serve::prefix::PrefixScope;
use std::time::{Duration, Instant};

use super::super::{
    cache::backing::PageBacking,
    paged_prefix::{Checkpoint, CheckpointShape, Restore, Restored},
    Result, Session,
};

const MIN_PREFIX: usize = 512;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Outcome {
    Anonymous,
    Empty,
    TokenMismatch,
    ShapeMismatch,
    ModeMismatch,
    Ram,
    Disk,
    Unreadable,
}

impl Outcome {
    fn label(self) -> &'static str {
        match self {
            Self::Anonymous => "anonymous",
            Self::Empty => "empty",
            Self::TokenMismatch => "token_mismatch",
            Self::ShapeMismatch => "shape_mismatch",
            Self::ModeMismatch => "mode_mismatch",
            Self::Ram => "ram",
            Self::Disk => "disk",
            Self::Unreadable => "unreadable",
        }
    }
}

pub(super) struct Metadata {
    tokens: Box<[u32]>,
    mode: Guidance,
    shape: CheckpointShape,
}

impl Payload for Checkpoint {
    fn bytes(&self) -> u64 {
        self.bytes() as u64
    }
    fn write_disk(&self, out: &mut PageBacking) -> std::io::Result<()> {
        self.write_parked(out)
    }
}

fn boundary(
    tokens: usize,
    width: usize,
    budget: u64,
    state_bytes: impl Fn(usize) -> usize,
) -> usize {
    // Search only complete native chunks and never consume the final prompt token.
    let mut high = tokens.saturating_sub(1) / width;
    let mut low = 0;
    while low < high {
        let mid = (low + high).div_ceil(2);
        let pos = mid * width;
        if (state_bytes(pos) as u64 + (pos * size_of::<u32>()) as u64) <= budget {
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

pub(super) type Cache = Parking<PrefixScope, Metadata, Checkpoint>;

pub(super) fn cache(limits: Limits) -> Cache {
    Parking::new(limits)
}

pub(super) fn prefill(
    session: &mut Session<'_>,
    mut turn: Option<&mut Turn<'_, PrefixScope, Metadata, Checkpoint>>,
    tokens: &[u32],
    cancelled: impl Fn() -> bool,
) -> Result<Option<u32>> {
    assert!(session.pos == 0 && session.pending.is_none());
    let started = Instant::now();
    if cancelled() {
        return Ok(None);
    }
    let before = session.engine.cache.full_cap();
    let mode = session.engine.guidance();
    let time = Instant::now();
    let Some((outcome, reused, mut bytes, restored_page_rows)) = (match turn.as_deref_mut() {
        None => Some((Outcome::Anonymous, 0, 0, 0)),
        Some(turn) => restore(session, turn, tokens, mode, &cancelled)?,
    }) else {
        return Ok(None);
    };
    let restore = if reused == 0 {
        Duration::ZERO
    } else {
        time.elapsed()
    };
    if cancelled() {
        return Ok(None);
    }
    let reserve_started = Instant::now();
    session.engine.reserve(tokens.len())?;
    let reserve_ms = reserve_started.elapsed().as_secs_f64() * 1000.;
    let mut snapshot_page_rows = 0;
    let mut capture = Duration::ZERO;
    let mut pos = reused;
    if let Some(turn) = turn {
        let end = boundary(
            tokens.len(),
            session.engine.prefill_width,
            turn.payload_budget(),
            |pos| session.engine.checkpoint_size(pos),
        );
        if end > pos {
            if !session.prefill_range(pos, &tokens[pos..end], false, Some(&cancelled))?
                || cancelled()
            {
                return Ok(None);
            }
            let time = Instant::now();
            let token_bytes = size_of_val(&tokens[..end]) as u64;
            let payload = session.engine.checkpoint_size(end) as u64;
            if turn.capture(token_bytes, payload, || -> Result<_> {
                let Some((shape, state)) = session.engine.capture_checkpoint(end, &cancelled)?
                else {
                    return Ok(None);
                };
                snapshot_page_rows = shape.dense.pos - shape.dense.dense_rows;
                let metadata = Metadata {
                    tokens: tokens[..end].into(),
                    mode,
                    shape,
                };
                Ok(Some((metadata, state)))
            })? {
                bytes = token_bytes + payload;
            }
            if cancelled() {
                return Ok(None);
            }
            capture = time.elapsed();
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
    session.commit_prefill(tokens.len(), tokens.len(), started);
    let after = session.engine.cache.full_cap();
    eprintln!("[inkling] Messages prefix: outcome={} logical={} processed={} restored_page_rows={restored_page_rows} snapshot_page_rows={snapshot_page_rows} snapshot_bytes={bytes} capture_ms={:.3} restore_ms={:.3} full_cap_before={before} full_cap_after={after} reserve_ms={reserve_ms:.3} prefill_ms={:.3}",
        outcome.label(), tokens.len(), tokens.len() - reused,
        capture.as_secs_f64() * 1000., restore.as_secs_f64() * 1000., started.elapsed().as_secs_f64() * 1000.);
    Ok(Some(first))
}

fn restore(
    session: &mut Session<'_>,
    turn: &mut Turn<'_, PrefixScope, Metadata, Checkpoint>,
    tokens: &[u32],
    mode: Guidance,
    cancelled: &impl Fn() -> bool,
) -> Result<Option<(Outcome, usize, u64, usize)>> {
    let Some((meta, snapshot)) = turn.checkpoint() else {
        return Ok(Some((Outcome::Empty, 0, 0, 0)));
    };
    if let Some(miss) = incompatible(&meta.tokens, meta.mode, tokens, mode) {
        return Ok(Some((miss, 0, 0, 0)));
    }
    let (source, outcome, bytes) = match snapshot {
        Residence::Ram(state) => (Restore::Ram(state), Outcome::Ram, state.bytes() as u64),
        Residence::Disk(file) => (Restore::Disk(file), Outcome::Disk, file.len_bytes()),
    };
    match session
        .engine
        .restore_checkpoint(&meta.shape, source, cancelled)?
    {
        Restored::Ready => Ok(Some((
            outcome,
            meta.tokens.len(),
            bytes + size_of_val(meta.tokens.as_ref()) as u64,
            meta.shape.dense.pos - meta.shape.dense.dense_rows,
        ))),
        Restored::NoRoom => Ok(Some((Outcome::ShapeMismatch, 0, 0, 0))),
        Restored::Incompatible => {
            turn.discard();
            Ok(Some((Outcome::ShapeMismatch, 0, 0, 0)))
        }
        Restored::Unreadable => {
            // The device may have received part of a disposable image.
            session.engine.reset()?;
            turn.discard();
            Ok(Some((Outcome::Unreadable, 0, 0, 0)))
        }
        Restored::Cancelled => Ok(None),
    }
}

fn incompatible(
    saved: &[u32],
    saved_mode: Guidance,
    tokens: &[u32],
    mode: Guidance,
) -> Option<Outcome> {
    if mode != saved_mode {
        Some(Outcome::ModeMismatch)
    } else if tokens.len() <= saved.len() || !tokens.starts_with(saved) {
        Some(Outcome::TokenMismatch)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hit_requires_strict_canonical_extension_and_matching_mode() {
        let saved = [1, 127, 13];
        let mode = Guidance::Hidden;
        assert!(matches!(
            incompatible(&saved, mode, &[1, 127, 13, 6], Guidance::Off),
            Some(Outcome::ModeMismatch)
        ));
        assert!(matches!(
            incompatible(&saved, mode, &saved, mode),
            Some(Outcome::TokenMismatch)
        ));
        assert!(matches!(
            incompatible(&saved, mode, &[1, 127, 14, 6], mode),
            Some(Outcome::TokenMismatch)
        ));
        assert!(incompatible(&saved, mode, &[1, 127, 13, 6], mode).is_none());
    }

    #[test]
    fn aligned_boundary_leaves_suffix_and_counts_token_key() {
        let budget = 512 << 20;
        assert_eq!(boundary(512, 16, budget, |_| 0), 0);
        assert_eq!(boundary(513, 16, budget, |_| 0), 512);
        assert_eq!(boundary(1024, 16, budget, |_| 0), 1008);
        assert_eq!(
            boundary(4096, 16, budget, |n| budget as usize - 4096 + n * 4),
            512
        );
        assert_eq!(boundary(4096, 16, budget, |_| budget as usize), 0);
    }
}
