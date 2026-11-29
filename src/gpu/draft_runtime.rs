use super::model::EXT;
use super::native_draft::Drafter;
use super::schedule::verify_graph::{CaptureUnavailable, Verify, WIDTH};
use super::{Engine, Guidance, Opts, Result, Sampler, Session};
use crate::assets::{self, DraftKind};
use crate::cli::{cli_runtime::InferenceSession, DrafterChoice};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

// A bound on optional draft state, not the target context limit.
const DRAFT_CONTEXT: usize = 24_576;

#[derive(Clone, Copy)]
enum Detector {
    Ready,
    CheckLive,
    Scalar { pos: usize, id: u32 },
}

pub(super) struct DraftRuntime {
    // Its journal is bound into the target graph. Remove the tap binding and retire
    // that graph before dropping the verifier or releasing the producer.
    verify: Verify,
    producer: Arc<Mutex<Drafter>>,
    context: usize,
    windows: u64,
    accepted: u64,
    detector: Detector,
    mode: &'static str,
}

impl DraftRuntime {
    pub(super) fn counts(&self) -> (&'static str, u64, u64) {
        (self.mode, self.windows, self.accepted)
    }

    fn tap_rows(context: usize) -> usize {
        context.min(super::prefill::MAX_IQ3_WIDE).max(WIDTH)
    }

    fn consumer(&self) -> Box<super::device::draft_taps::Consume> {
        let producer = Arc::downgrade(&self.producer);
        Box::new(move |stream, pos, ids, buf| {
            producer.upgrade().expect("bound drafter").lock().unwrap().commit(stream, pos, ids, buf)
        })
    }

    fn bind(&self, e: &mut Engine, start: usize) -> Result<()> {
        e.device.attach_draft_taps(Self::tap_rows(self.context), start, self.consumer())
    }

    fn open(e: &mut Engine, kind: DraftKind, model: &Path, registered: bool) -> Result<Self> {
        if !registered && !assets::is_draft_target(model)? {
            return Err("the packaged draft models require the registered Inkling-2-Mini UD-IQ3_XXS target; use --model iq3".into());
        }
        let paths = assets::resolve_draft(kind)?;
        let context = e.position_limit().min(DRAFT_CONTEXT);
        // Engine owns the mapped GGUF and resident output head; the Runtime retires
        // its producer before those owners are released or rebound.
        let producer = Arc::new(Mutex::new(unsafe { Drafter::open(e, context, &paths)? }));
        let verify = Verify::new(e)?;
        let mode = match kind {
            DraftKind::DSpark => "dspark",
            DraftKind::DFlash2 => "dflash2",
        };
        let result = Self {
            verify,
            producer,
            context,
            windows: 0,
            accepted: 0,
            detector: Detector::Ready,
            mode,
        };
        if let Err(error) = result.bind(e, 0) {
            e.device.release_verify()?;
            return Err(error);
        }
        let [workspace, extra] = result.producer.lock().unwrap().bytes();
        eprintln!(
            "[inkling] drafter={mode} verifier=W{WIDTH} feature_context={context} producer_bytes={workspace} operand_bytes={extra}"
        );
        Ok(result)
    }
}

#[cfg(feature = "serve")]
pub(super) struct DraftSource {
    producer: Arc<Mutex<Drafter>>,
    context: usize,
    mode: &'static str,
    charge: usize,
}

#[cfg(feature = "serve")]
impl DraftSource {
    fn open(e: &mut Engine, kind: DraftKind, model: &Path, registered: bool) -> Result<Self> {
        if !registered && !assets::is_draft_target(model)? {
            return Err("the packaged draft models require the registered Inkling-2-Mini UD-IQ3_XXS target; use --model iq3".into());
        }
        let paths = assets::resolve_draft(kind)?;
        let context = e.position_limit().min(DRAFT_CONTEXT);
        let producer = unsafe { Drafter::open(e, context, &paths)? };
        e.device.load_speculation()?;
        e.device.load_verify_graph(&e.model, WIDTH)?;
        let mode = match kind { DraftKind::DSpark => "dspark", DraftKind::DFlash2 => "dflash2" };
        let charge = producer.context_bytes() + Verify::sequence_bytes(e)
            + super::device::whole_decode::VerifyBuffers::DEVICE_BYTES
            + DraftRuntime::tap_rows(context) * super::device::draft_taps::TAP_ROW_WORDS * size_of::<u16>();
        let [native, operands] = producer.bytes();
        eprintln!("[concurrency] event=drafter-owner drafter={mode} owners=1 native_bytes={native} operands_bytes={operands} sequence_draft_device_bytes={charge}");
        Ok(Self { producer: Arc::new(Mutex::new(producer)), context, mode, charge })
    }

    pub(super) fn charge(&self, extent: usize) -> usize {
        if extent <= self.context { self.charge } else { 0 }
    }

    pub(super) fn attach(&self, e: &Engine, cache: &super::Geometry, buffers: &mut super::device::SequenceBuffers) -> Result<DraftRuntime> {
        let producer = Drafter::fork_context(&self.producer)?;
        let runtime = DraftRuntime {
            verify: Verify::for_sequence(e, cache)?,
            producer: Arc::new(Mutex::new(producer)),
            context: self.context,
            windows: 0,
            accepted: 0,
            detector: Detector::Ready,
            mode: self.mode,
        };
        let stream = &e.device.stream;
        buffers.whole.verify = Some(e.device.whole_decode.verify.as_ref().expect("shared verifier table").for_sequence(stream)?);
        buffers.whole.enabled = true;
        buffers.taps = Some(super::device::draft_taps::DraftTaps::new(stream, DraftRuntime::tap_rows(self.context), 0, runtime.consumer())?);
        Ok(runtime)
    }
}

impl Engine {
    pub(super) fn configure_decode(
        &mut self,
        opts: &Opts,
        command: &str,
        exclusive: bool,
    ) -> Result<()> {
        let valid_command = matches!(command, "run" | "chat" | "serve");
        let blocked = if !valid_command
            || opts.local_slots
            || opts.reuse_prefix_tokens.is_some()
        {
            Some("drafting requires run, chat, or serve without local slot reuse")
        } else if !self.prefill.is_fast() || self.guidance() != Guidance::Hidden {
            Some("drafting requires the Fast GPU profile and Hidden guidance")
        } else if opts.kv4.is_some() || opts.kv8 || opts.kv_v8_on_spill {
            Some("drafting requires dense FP16 KV; explicit KV modes are unchanged")
        } else if self.model.uses_mixed_iq() || !self.device.uses_native_iq3_prefill() {
            Some("drafting requires native IQ3; use --model iq3")
        } else {
            None
        };
        self.device.whole_decode.enabled = blocked.is_none() && !self.device.has_imsa()
            && (self.device.patch_plan().is_empty() || self.device.implants.has_stock_loop_escape());
        let blocked = blocked.or_else(|| {
            (self.device.has_imsa()
                || (!self.device.patch_plan().is_empty() && !self.device.implants.has_stock_loop_escape()))
                .then_some("only stock loop-escape is verified for speculative decode; use --no-patch only if desired")
        }).or_else(|| {
            (!self.device.can_capture_whole_decode()).then_some(
                "drafting requires wholly resident native IQ3 weights and the standard arena",
            )
        });
        if opts.drafter == DrafterChoice::Off || !valid_command {
            return Ok(());
        }
        if let Some(reason) = blocked {
            if opts.drafter.explicit() {
                return Err(format!("requested native drafter is unavailable: {reason}; use --drafter off for ordinary decode").into());
            }
            let fallback = if self.device.can_capture_whole_decode() {
                "whole B1 where eligible"
            } else {
                "ordinary decode"
            };
            eprintln!("[inkling] drafter auto: {fallback} ({reason})");
            return Ok(());
        }
        if self.position_limit() <= WIDTH {
            let reason = "context leaves no room for a four-row target window";
            if opts.drafter.explicit() {
                return Err(reason.into());
            }
            eprintln!("[inkling] drafter auto: whole B1 ({reason})");
            return Ok(());
        }
        let kind = if opts.drafter == DrafterChoice::DFlash2 {
            DraftKind::DFlash2
        } else {
            DraftKind::DSpark
        };
        #[cfg(feature = "serve")]
        if !exclusive {
            match DraftSource::open(self, kind, Path::new(&opts.model), opts.registered_iq3) {
                Ok(source) => self.draft_source = Some(source),
                Err(error) if !opts.drafter.explicit() => {
                    super::reload::drain(&self.device.stream)?;
                    self.device.release_verify()?;
                    eprintln!("[inkling] drafter auto: ordinary decode ({error})");
                }
                Err(error) => return Err(error),
            }
            return Ok(());
        }
        #[cfg(not(feature = "serve"))]
        let _ = exclusive;
        match DraftRuntime::open(self, kind, Path::new(&opts.model), opts.registered_iq3) {
            Ok(runtime) => self.draft = Some(runtime),
            Err(error) if !opts.drafter.explicit() => {
                // No target work was submitted. Only continue if the stream remains usable.
                super::reload::drain(&self.device.stream)?;
                self.device.release_verify()?;
                eprintln!("[inkling] drafter auto: whole B1 ({error})");
            }
            Err(error) => {
                return Err(format!(
                    "cannot open requested drafter: {error}; use --drafter off for ordinary decode"
                )
                .into());
            }
        }
        Ok(())
    }

    pub(super) fn reset_drafting(&mut self) -> Result<()> {
        let Some(mut runtime) = self.draft.take() else {
            return Ok(());
        };
        runtime.detector = Detector::Ready;
        let reset = (|| {
            if self.device.draft_capacity().is_some() {
                self.device.align_draft_taps(0)?;
                runtime.producer.lock().unwrap().reset()
            } else {
                runtime.producer.lock().unwrap().reset()?;
                runtime.bind(self, 0)
            }
        })();
        self.draft = Some(runtime);
        reset
    }

    #[cfg(feature = "serve")]
    pub(super) fn draft_checkpoint_bytes(&self, pos: usize) -> Option<u64> {
        self.device.draft_capacity()?;
        self.draft
            .as_ref()?
            .producer
            .lock()
            .unwrap()
            .checkpoint_bytes(pos)
    }

    #[cfg(feature = "serve")]
    pub(super) fn capture_draft_checkpoint(
        &mut self,
        pos: usize,
    ) -> Result<super::native_draft::Checkpoint> {
        self.device.check_draft_frontier(pos)?;
        self.draft
            .as_ref()
            .expect("eligible drafter")
            .producer
            .lock()
            .unwrap()
            .save_checkpoint(pos)
    }

    #[cfg(feature = "serve")]
    pub(super) fn resume_draft_checkpoint(
        &mut self,
        pos: usize,
        checkpoint: &super::native_draft::Checkpoint,
    ) -> Result<Option<bool>> {
        let Some(mut runtime) = self.draft.take() else {
            return Ok(None);
        };
        runtime.detector = Detector::Ready;
        let result = (|| {
            let Some(live) = runtime
                .producer
                .lock()
                .unwrap()
                .restore_checkpoint(pos, checkpoint)?
            else {
                return Ok(None);
            };
            if self.device.draft_capacity().is_some() {
                self.device.align_draft_taps(pos)?;
            } else {
                runtime.bind(self, pos)?;
            }
            Ok(Some(live))
        })();
        self.draft = Some(runtime);
        result
    }

    pub(super) fn bypass_drafting(&mut self, reason: &str, release: bool) -> Result<()> {
        if self.draft.is_some() {
            let active = self.device.draft_capacity().is_some();
            self.device.remove_draft_taps()?;
            if release {
                self.device.release_verify()?;
                self.draft = None;
            }
            if active {
                eprintln!("[inkling] drafter bypass: {reason}");
            }
        }
        Ok(())
    }

    pub(super) fn limit_draft_extent(&mut self, end: usize) -> Result<()> {
        if self.draft.as_ref().is_some_and(|d| end > d.context) {
            self.bypass_drafting(
                "target outgrew draft context; preserving target history",
                true,
            )?;
        }
        Ok(())
    }

    pub(super) fn draft_counts(&self) -> Option<(&'static str, u64, u64)> {
        self.draft.as_ref().map(DraftRuntime::counts)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // Device owns pointer-bearing executable objects and the tap closure. Drain and
        // retire both before the borrowed resident head/model or journal can be dropped.
        if self.draft.is_some() {
            if let Err(error) = self.bypass_drafting("session retired", true) {
                eprintln!("[inkling] drafter teardown: {error}");
            }
        }
    }
}

pub(super) enum Group {
    Scalar,
    Progress { consumed: usize, next: u32 },
    Stopped,
}

impl Session<'_> {
    pub(super) fn draft_group(
        &mut self,
        root: u32,
        remaining: usize,
        sampler: &mut Sampler,
        on_token: &mut impl FnMut(u32) -> bool,
    ) -> Result<Group> {
        let e = &self.engine;
        let pos = self.pos;
        let end = pos + WIDTH;
        let detector = e.draft.as_ref().map(|d| d.detector);
        if matches!(detector, Some(Detector::Scalar { pos: cut, id }) if (cut, id) == (pos, root)) {
            self.engine.draft.as_mut().unwrap().detector = Detector::CheckLive;
            return Ok(Group::Scalar);
        }
        if root == self.eos
            || remaining <= WIDTH
            || self.ctx_left() < WIDTH
            || e.device.draft_capacity().is_none()
            || !e.device.can_capture_whole_decode()
            || !e.dense_covers(end)
            || end >= e.device.toks.len()
            || pos % EXT + WIDTH > e.cache.capacities_now()[0]
            || e.draft.as_ref().is_none_or(|d| end > d.context)
        {
            return Ok(Group::Scalar);
        }
        let mut runtime = self.engine.draft.take().expect("bound taps own a drafter");
        let result: Result<Group> = (|| {
            let device = &self.engine.device;
            if matches!(runtime.detector, Detector::CheckLive)
                && device.implants.has_stock_loop_escape()
                && device.implants.stock_loop_active(&device.stream)?
            {
                return Ok(Group::Scalar);
            }
            runtime.detector = Detector::Ready;
            self.engine.device.check_draft_frontier(pos)?;
            let rows = NonNull::new(
                runtime
                    .producer
                    .lock()
                    .unwrap()
                    .propose_device(root, pos)?
                    .cast_mut(),
            )
            .ok_or("native drafter returned a null proposal")?;
            let sampled = !sampler.greedy();
            let checked = runtime.verify.check(self.engine, pos, root, self.eos, rows, sampled)?;
            let receipt = &checked.receipt;
            let offered = receipt[7] as usize;
            assert!((1..=WIDTH).contains(&offered));
            let valid = offered.min(checked.safe_rows);
            runtime.windows += 1;
            if valid == 0 || offered == 1 {
                runtime.verify.commit(self.engine, pos, 0)?;
                if valid == 0 {
                    runtime.detector = Detector::CheckLive;
                }
                return Ok(Group::Scalar);
            }
            let mut ids = [root; WIDTH];
            ids[1..valid].copy_from_slice(&receipt[..valid - 1]);
            let attempted = walk(
                self,
                &ids[..valid],
                |session, id, row| session.offer_token(id, remaining - row, on_token),
                |session, row| checked.predict(session.engine, row, sampler),
            );
            let Walk { keep, next } = match attempted {
                Ok(walk) => walk,
                Err(error) => {
                    runtime.verify.commit(self.engine, pos, 0)?;
                    return Err(error);
                }
            };
            runtime.verify.commit_selected(self.engine, pos, keep, sampled.then_some(next).flatten())?;
            if let Some(id) = checked.crossing_offer(keep, next) {
                runtime.detector = Detector::Scalar { pos: pos + keep, id };
            }
            if keep > 0 {
                self.engine.device.publish_draft(pos, &ids[..keep])?;
                self.pos = pos + keep;
                runtime.accepted += keep as u64;
            }
            Ok(match next {
                None => Group::Stopped,
                Some(next) => Group::Progress { consumed: keep, next },
            })
        })();
        self.engine.draft = Some(runtime);
        if let Err(error) = &result {
            if error.is::<CaptureUnavailable>() {
                self.engine.bypass_drafting(&error.to_string(), true)?;
                return Ok(Group::Scalar);
            }
        }
        result
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Walk {
    pub keep: usize,
    pub next: Option<u32>,
}

/// Follow the target's selection from each consumed row. A callback stop leaves
/// that token pending and does not draw from its distribution.
pub(in crate::gpu) fn walk<S>(
    state: &mut S,
    ids: &[u32],
    mut consume: impl FnMut(&mut S, u32, usize) -> bool,
    mut predict: impl FnMut(&mut S, usize) -> Result<u32>,
) -> Result<Walk> {
    for (row, &id) in ids.iter().enumerate() {
        if !consume(state, id, row) {
            return Ok(Walk { keep: row, next: None });
        }
        let next = predict(state, row)?;
        if ids.get(row + 1) != Some(&next) {
            return Ok(Walk { keep: row + 1, next: Some(next) });
        }
    }
    unreachable!("a verifier window always contains a root")
}

#[cfg(test)]
mod sampled_tests;
