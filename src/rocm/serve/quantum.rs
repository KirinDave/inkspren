use super::super::{Sampler, Session};
use crate::cli_runtime::InferenceSession;
use crate::serve::Failure;
use std::{ops::Range, time::Instant};

pub(super) fn internal(error: Box<dyn std::error::Error>) -> Failure {
    Failure::Internal(error.to_string())
}

pub(super) fn next_prompt_rows(
    pos: usize,
    end: usize,
    capture_at: Option<usize>,
    width: usize,
) -> Range<usize> {
    let limit = capture_at.filter(|&boundary| boundary > pos).unwrap_or(end);
    pos..(pos + width).min(limit)
}

pub(super) fn prefill(
    session: &mut Session<'_>,
    full: &[u32],
    capture_at: Option<usize>,
    sampler: &mut Sampler,
    cancelled: impl Fn() -> bool,
) -> Result<(), Failure> {
    let started = Instant::now();
    let rows = next_prompt_rows(
        session.pos,
        full.len(),
        capture_at,
        session.engine.prefill_width,
    );
    let end = rows.end;
    let emit = end == full.len();
    // A full scheduling quantum has no transient wide lease. The final sample
    // consumes the shared logits before another request can touch scratch.
    if !session
        .prefill_range(rows.start, &full[rows], emit, Some(&cancelled))
        .map_err(internal)?
        || cancelled()
    {
        return Err(Failure::Cancelled);
    }
    if emit {
        let first = session.engine.next_token(end).map_err(internal)?;
        session.pending = Some(if sampler.greedy() {
            first
        } else {
            sampler.sample(&session.engine.logits().map_err(internal)?)
        });
        session.stats.prompt_tokens = full.len();
    }
    session.pos = end;
    session.stats.prompt_time += started.elapsed();
    Ok(())
}

pub(super) fn decode(
    session: &mut Session<'_>,
    maximum: usize,
    sampler: &mut Sampler,
    mut emit: impl FnMut(u32) -> Result<(), Failure>,
) -> Result<bool, Failure> {
    let started = Instant::now();
    let token = session
        .pending
        .expect("prefill or previous decode selected a token");
    session.stats.gen_tokens += 1;
    emit(token)?;
    if token == session.eos || session.stats.gen_tokens == maximum || session.ctx_left() == 0 {
        session.stats.gen_time += started.elapsed();
        return Ok(true);
    }
    if session.stats.gen_tokens == 1 && session.engine.model.is_iq3() {
        #[cfg(feature = "rocm-iq3")]
        if let Some(pager) = &mut session.engine.pager {
            pager
                .promote_for_decode(&session.engine.device)
                .map_err(internal)?;
        }
    }
    let greedy = sampler.greedy();
    if !greedy {
        session
            .engine
            .set_tokens(session.pos, &[token])
            .map_err(internal)?;
    }
    session
        .engine
        .step_inner(session.pos, token, true, greedy, true)
        .map_err(internal)?;
    session.pos += 1;
    session.pending = Some(if greedy {
        session.engine.next_token(session.pos).map_err(internal)?
    } else {
        sampler.sample(&session.engine.logits().map_err(internal)?)
    });
    session.stats.gen_time += started.elapsed();
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunking_preserves_unaligned_restore_capture_and_tail() {
        let mut pos = 108;
        let mut chunks = Vec::new();
        while pos < 1_051 {
            let rows = next_prompt_rows(pos, 1051, Some(768), 256);
            pos = rows.end;
            chunks.push(rows);
        }
        assert_eq!(
            chunks,
            [108..364, 364..620, 620..768, 768..1024, 1024..1051]
        );
    }
}
