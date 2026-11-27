use super::parking::{Parking, Payload, Residence, Turn};
use crate::guidance::Guidance;
use crate::serve::parking::Limits;
use crate::serve::prefix::{PrefixAccess, PrefixScope};
use std::time::{Duration, Instant};

use super::super::prompt_prefix::{boundary, strict_match};
use super::super::{
    cache::backing::PageBacking,
    paged_prefix::{Checkpoint, CheckpointShape, Restore, Restored},
    Engine, Result, Session,
};

#[derive(Clone, Copy)]
pub(super) struct Bound {
    pub tokens: usize,
    pub ttl: crate::serve::cache_control::Ttl,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Outcome {
    Disabled,
    Miss,
    ShapeMismatch,
    Ram,
    Disk,
    Unreadable,
}

impl Outcome {
    fn label(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::Miss => "miss",
            Self::ShapeMismatch => "shape_mismatch",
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
    ttl: Option<crate::serve::cache_control::Ttl>,
}

impl Payload for Checkpoint {
    fn bytes(&self) -> u64 {
        self.bytes() as u64
    }
    fn write_disk(&self, out: &mut PageBacking) -> std::io::Result<()> {
        self.write_parked(out)
    }
}

pub(super) type Cache = Parking<Option<PrefixScope>, Metadata, Checkpoint>;
type Lease<'a> = Turn<'a, Option<PrefixScope>, Metadata, Checkpoint>;

pub(super) fn cache(limits: Limits) -> Cache {
    Parking::new(limits)
}

pub(super) fn maintain(cache: &mut Cache, now: Duration) {
    cache.expire(now, |m| m.ttl.map(|ttl| ttl.duration()));
    cache.maintain(now);
}

pub(super) fn next_deadline(cache: &Cache) -> Option<Duration> {
    cache
        .next_deadline()
        .into_iter()
        .chain(cache.next_expiry(|m| m.ttl.map(|ttl| ttl.duration())))
        .min()
}

fn capture_boundary(
    tokens: usize,
    bounds: &[Bound],
    width: usize,
    budget: u64,
    state_bytes: impl Fn(usize) -> usize,
) -> (usize, Option<crate::serve::cache_control::Ttl>) {
    if bounds.is_empty() {
        return (boundary(tokens, width, budget, state_bytes), None);
    }
    let mut best = (0, None);
    for bound in bounds {
        let cap = bound.tokens.min(tokens.saturating_sub(1));
        let pos = boundary(cap + 1, width, budget, &state_bytes);
        if pos > best.0 {
            best = (pos, Some(bound.ttl));
        }
    }
    best
}

pub(super) fn turn<'a>(
    cache: &'a mut Cache,
    access: PrefixAccess,
    tokens: &[u32],
    bounds: &[Bound],
    engine: &Engine,
    now: Duration,
) -> Option<Lease<'a>> {
    cache.expire(now, |m| m.ttl.map(|ttl| ttl.duration()));
    let cap = bounds.last().map_or(tokens.len(), |b| b.tokens);
    let hint = match access {
        PrefixAccess::Headerless => None,
        PrefixAccess::Scoped(hint) => Some(hint),
        PrefixAccess::Cold => return None,
    };
    let mode = engine.guidance();
    let hint_bytes = hint.as_ref().map_or(0, PrefixScope::bytes);
    Some(
        cache.turn_distinct(hint.clone(), hint_bytes, |saved_hint, meta| {
            let compatible = mode == meta.mode
                && meta.tokens.len() <= cap
                && engine.checkpoint_compatible(&meta.shape);
            match_score(
                &meta.tokens,
                tokens,
                compatible,
                hint.is_some() && hint == *saved_hint,
            )
        }),
    )
}

pub(super) fn match_score(
    saved: &[u32],
    tokens: &[u32],
    compatible: bool,
    exact_hint: bool,
) -> Option<(usize, bool)> {
    (compatible && strict_match(saved, tokens)).then_some((saved.len(), exact_hint))
}

pub(super) fn prefill(
    session: &mut Session<'_>,
    mut turn: Option<&mut Lease<'_>>,
    tokens: &[u32],
    bounds: &[Bound],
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
        None => Some((Outcome::Disabled, 0, 0, 0)),
        Some(turn) => restore(session, turn, &cancelled)?,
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
        let (end, ttl) = capture_boundary(
            tokens.len(),
            bounds,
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
                    ttl,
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
    turn: &mut Lease<'_>,
    cancelled: &impl Fn() -> bool,
) -> Result<Option<(Outcome, usize, u64, usize)>> {
    let Some((meta, snapshot)) = turn.checkpoint() else {
        return Ok(Some((Outcome::Miss, 0, 0, 0)));
    };
    let (read, status) = read_snapshot(session, meta, snapshot, cancelled)?;
    match status {
        Restored::Ready => turn.used(),
        Restored::Unreadable => turn.discard(),
        _ => {}
    }
    Ok(read)
}

type Readout = Option<(Outcome, usize, u64, usize)>;

fn read_snapshot(
    session: &mut Session<'_>,
    meta: &Metadata,
    snapshot: &Residence<Checkpoint>,
    cancelled: &impl Fn() -> bool,
) -> Result<(Readout, Restored)> {
    let (source, outcome, bytes) = match snapshot {
        Residence::Ram(state) => (Restore::Ram(state), Outcome::Ram, state.bytes() as u64),
        Residence::Disk(file) => (Restore::Disk(file), Outcome::Disk, file.len_bytes()),
    };
    let restored = session
        .engine
        .restore_checkpoint(&meta.shape, source, cancelled)?;
    let read = match restored {
        Restored::Ready => Some((
            outcome,
            meta.tokens.len(),
            bytes + size_of_val(meta.tokens.as_ref()) as u64,
            meta.shape.dense.pos - meta.shape.dense.dense_rows,
        )),
        Restored::NoRoom | Restored::Incompatible => Some((Outcome::ShapeMismatch, 0, 0, 0)),
        Restored::Unreadable => {
            // The device may have received only part of the image.
            session.engine.reset()?;
            Some((Outcome::Unreadable, 0, 0, 0))
        }
        Restored::Cancelled => None,
    };
    Ok((read, restored))
}

pub(super) type RequestClaim = super::parking::Claim<Option<PrefixScope>, Metadata, Checkpoint>;

pub(super) struct PlannedPrefix {
    pub reused: usize,
    pub capture: Option<Capture>,
}

#[derive(Clone, Copy)]
pub(super) struct Capture {
    pub at: usize,
    ttl: Option<crate::serve::cache_control::Ttl>,
}

pub(super) fn prepare_claim(
    session: &mut Session<'_>,
    parking: &Cache,
    mut claim: Option<&mut RequestClaim>,
    tokens: &[u32],
    bounds: &[Bound],
    cancelled: &impl Fn() -> bool,
) -> Result<Option<PlannedPrefix>> {
    if cancelled() {
        return Ok(None);
    }
    let mut reused = 0;
    if let Some(claim) = claim.as_deref_mut() {
        if let Some((meta, snapshot)) = claim.checkpoint() {
            let (read, status) = read_snapshot(session, meta, snapshot, cancelled)?;
            let Some((_, n, _, _)) = read else {
                return Ok(None);
            };
            match status {
                Restored::Ready => claim.used(),
                Restored::Unreadable => claim.discard(),
                _ => {}
            }
            reused = n;
        }
    }
    if cancelled() {
        return Ok(None);
    }
    session.engine.reserve(tokens.len())?;
    let capture = claim.and_then(|claim| {
        let (end, ttl) = capture_boundary(
            tokens.len(),
            bounds,
            session.engine.prefill_width,
            claim.payload_budget(parking),
            |pos| session.engine.checkpoint_size(pos),
        );
        (end > reused).then_some(Capture { at: end, ttl })
    });
    session.pos = reused;
    Ok(Some(PlannedPrefix { reused, capture }))
}

pub(super) fn capture_claim(
    session: &mut Session<'_>,
    parking: &mut Cache,
    claim: &mut RequestClaim,
    tokens: &[u32],
    capture: Capture,
    cancelled: &impl Fn() -> bool,
) -> Result<bool> {
    let end = capture.at;
    let token_bytes = size_of_val(&tokens[..end]) as u64;
    let payload = session.engine.checkpoint_size(end) as u64;
    let mode = session.engine.guidance();
    claim.capture(parking, token_bytes, payload, || -> Result<_> {
        let Some((shape, state)) = session.engine.capture_checkpoint(end, cancelled)? else {
            return Ok(None);
        };
        Ok(Some((
            Metadata {
                tokens: tokens[..end].into(),
                mode,
                shape,
                ttl: capture.ttl,
            },
            state,
        )))
    })
}

pub(super) fn claim(
    cache: &mut Cache,
    access: PrefixAccess,
    tokens: &[u32],
    bounds: &[Bound],
    engine: &Engine,
) -> Option<RequestClaim> {
    let hint = match access {
        PrefixAccess::Headerless => None,
        PrefixAccess::Scoped(hint) => Some(hint),
        PrefixAccess::Cold => return None,
    };
    let hint_bytes = hint.as_ref().map_or(0, PrefixScope::bytes);
    let mode = engine.guidance();
    let cap = bounds.last().map_or(tokens.len(), |b| b.tokens);
    let score = |saved_hint: &Option<PrefixScope>, meta: &Metadata| {
        match_score(
            &meta.tokens,
            tokens,
            mode == meta.mode
                && meta.tokens.len() <= cap
                && engine.checkpoint_compatible(&meta.shape),
            hint.is_some() && hint == *saved_hint,
        )
    };
    Some(if hint.is_some() {
        cache.claim_by(hint.clone(), hint_bytes, score)
    } else {
        cache.claim_distinct(None, hint_bytes, score)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hit_requires_strict_canonical_extension_and_compatibility() {
        let saved = [1, 127, 13];
        assert_eq!(match_score(&saved, &[1, 127, 13, 6], false, true), None);
        assert_eq!(match_score(&saved, &saved, true, true), None);
        assert_eq!(match_score(&saved, &[1, 127, 14, 6], true, true), None);
        assert_eq!(match_score(&saved, &[0, 1, 127, 13, 6], true, true), None);
        assert_eq!(
            match_score(&saved, &[1, 127, 13, 6], true, false),
            Some((3, false))
        );
    }

    #[test]
    fn marked_capture_aligns_down_and_never_overruns_the_last_mark() {
        use crate::serve::cache_control::Ttl;
        let bounds = [
            Bound {
                tokens: 530,
                ttl: Ttl::OneHour,
            },
            Bound {
                tokens: 790,
                ttl: Ttl::FiveMinutes,
            },
        ];
        assert_eq!(
            capture_boundary(1000, &bounds, 128, 9000, |_| 0),
            (768, Some(Ttl::FiveMinutes))
        );
        assert_eq!(
            capture_boundary(1000, &bounds, 128, 2400, |_| 0),
            (512, Some(Ttl::OneHour))
        );
        assert_eq!(
            capture_boundary(790, &bounds, 128, 9000, |_| 0),
            (768, Some(Ttl::FiveMinutes))
        );
        assert_eq!(
            capture_boundary(1000, &bounds[..1], 128, 9000, |_| 0),
            (512, Some(Ttl::OneHour))
        );
        assert_eq!(
            capture_boundary(
                1000,
                &[Bound {
                    tokens: 0,
                    ttl: Ttl::FiveMinutes
                }],
                128,
                9000,
                |_| 0
            ),
            (0, None)
        );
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
