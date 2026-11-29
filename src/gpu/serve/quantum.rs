use super::super::{Sampler, Session};
use crate::serve::Failure;
use std::{ops::Range, time::Instant};

pub(super) fn fail_if_context_lost(error: &(dyn std::error::Error + 'static)) {
    if let Some(error) = super::super::driver::lost_context(error) {
        crate::serve::worker_failed(error);
    }
}

pub(super) fn internal(error: Box<dyn std::error::Error>) -> Failure {
    fail_if_context_lost(error.as_ref());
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
    images: &[crate::gpu::ImageRows],
    capture_at: Option<usize>,
    plan_wide: bool,
    sampler: &mut Sampler,
    cancelled: impl Fn() -> bool,
) -> Result<usize, Failure> {
    let started = Instant::now();
    let engine = &mut session.engine;
    let boundary = capture_at.unwrap_or(full.len());
    if plan_wide {
        engine
            .try_wide_prefill(boundary, boundary - session.pos, images.is_empty())
            .map_err(internal)?;
    }
    let (_, width) = engine
        .device
        .prefill_geometry(engine.arena, engine.prefill_width);
    let rows = next_prompt_rows(session.pos, full.len(), capture_at, width);
    let end = rows.end;
    let emit = end == full.len();
    let result = if images.is_empty() {
        engine.prefill_range(rows.start, &full[rows], emit, Some(&cancelled), None)
    } else {
        engine.prefill_range_media(rows.start, &full[rows], emit, Some(&cancelled), None, images)
    };
    if let Err(error) = &result {
        fail_if_context_lost(error.as_ref());
    }
    if width > engine.prefill_width
        && (end == boundary || !matches!(result, Ok(true)) || cancelled())
    {
        engine
            .device
            .finish_wide_prefill(engine.arena, emit && matches!(result, Ok(true)))
            .map_err(internal)?;
    }
    if !result.map_err(internal)? || cancelled() {
        return Err(Failure::Cancelled);
    }
    if emit {
        session.pending = Some(session.choose(sampler).map_err(internal)?);
        session.stats.prompt_tokens = full.len();
    }
    session.pos = end;
    session.stats.prompt_time += started.elapsed();
    Ok(width)
}

pub(super) fn decode(
    session: &mut Session<'_>,
    maximum: usize,
    begin_solo: bool,
    sampler: &mut Sampler,
    mut emit: impl FnMut(u32) -> Result<(), Failure>,
) -> Result<bool, Failure> {
    if begin_solo {
        session.engine.device.begin_hot_turn();
    }
    let mut failure = None;
    let first = session.stats.gen_tokens == 0;
    let done = session.advance_decode(maximum, first, begin_solo, sampler, &mut |token| {
        match emit(token) {
            Ok(()) => true,
            Err(error) => { failure = Some(error); false }
        }
    }).map_err(internal)?;
    // The common advance treats EOS as a stop rather than a visible output.
    if done && session.pending == Some(session.eos) {
        emit(session.eos)?;
    }
    failure.map_or(Ok(done), Err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poisoned_driver_error_exits_worker_but_out_of_memory_stays_local() {
        use super::super::super::driver;
        use std::process::Command;

        const CHILD: &str = "INK_TEST_FATAL_WORKER";
        if std::env::var_os(CHILD).is_some() {
            let _ = internal(Box::new(driver::Error(driver::ILLEGAL_ADDRESS_STATUS)));
            panic!("poisoned worker survived");
        }
        assert!(matches!(
            internal(Box::new(driver::Error(driver::OOM_STATUS))),
            Failure::Internal(_)
        ));
        let path = module_path!().split_once("::").unwrap().1;
        let test = format!("{path}::poisoned_driver_error_exits_worker_but_out_of_memory_stays_local");
        let child = Command::new(std::env::current_exe().unwrap())
            .args(["--nocapture", "--exact", &test])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert_eq!(child.status.code(), Some(70), "{child:?}");
        assert!(String::from_utf8_lossy(&child.stderr).contains("fatal Messages worker failure"));
    }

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
