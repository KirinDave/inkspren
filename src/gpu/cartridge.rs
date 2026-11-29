//! Dense FP16 cartridge boundary. Rows are chronological and independent of the device pitch.
use super::{
    cache::Encoding,
    driver,
    model::{EXT, HD, NCH, NKV, N_SLOT},
    reload, Engine, Profile, Sampler, Session, SessionKind, Stats,
};
use crate::{
    cli::{cli_runtime::InferenceSession, DrafterChoice},
    guidance::Guidance,
    Result, Tokenizer,
};
use std::ops::Range;

pub const SLIDING_ROWS: usize = EXT;
pub const CONV_WORDS: usize = N_SLOT * NCH * 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Full,
    Sliding,
}

/// Separate K and V vectors in `[ascending physical-state slot within family][head][row][lane]` order.
pub struct Planes {
    pub keys: Vec<u16>,
    pub values: Vec<u16>,
}

pub struct Native {
    engine: Engine,
    position: usize,
}

impl Native {
    pub fn open(
        path: &str,
        registered_iq3: bool,
        cap: Option<usize>,
        guidance: Guidance,
        drafter: DrafterChoice,
    ) -> Result<Self> {
        #[allow(unused_mut)]
        let mut engine = Engine::load_encoded(
            path,
            cap,
            driver::device_ordinal()?,
            SessionKind::Command,
            guidance,
            Profile::Fast,
            reload::Placement::Untracked,
            Encoding::Fp16,
        )?;
        if engine.guidance() != guidance || !engine.prefill.is_fast() {
            return Err(
                "native cartridge engine did not select the requested guidance and Fast prefill"
                    .into(),
            );
        }
        if engine.model.uses_packed_iq() && !engine.device.uses_native_iq3_prefill() {
            return Err("IQ3 cartridge path requires native experts".into());
        }
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        engine.configure_cartridge_drafter(std::path::Path::new(path), registered_iq3, drafter)?;
        #[cfg(not(all(feature = "rocm", feature = "iq3")))]
        let _ = (registered_iq3, drafter);
        Ok(Self {
            engine,
            position: 0,
        })
    }

    pub fn tokenizer(&self) -> Tokenizer {
        Tokenizer::load(&self.engine.model.g)
    }
    pub fn vocab(&self) -> usize {
        self.engine.model.n_vocab
    }
    pub fn guidance(&self) -> Guidance {
        self.engine.guidance()
    }
    pub fn position(&self) -> usize {
        self.position
    }
    pub fn limit(&self) -> usize {
        self.engine.position_limit()
    }
    pub fn cache_bytes(&self) -> [usize; 2] {
        [
            self.engine.device.full.buffer().num_bytes(),
            self.engine.device.swa.buffer().num_bytes(),
        ]
    }
    pub fn slot_map(&self) -> [bool; N_SLOT] {
        std::array::from_fn(|s| self.engine.cache.is_full(s))
    }
    pub fn reset(&mut self) -> Result<()> {
        self.engine.reset()?;
        self.position = 0;
        Ok(())
    }

    pub fn prepare(&mut self, end: usize) -> Result<()> {
        self.engine.check_position(end)?;
        if self.engine.pager.is_none() {
            self.engine.cache.reserve_dense(
                end,
                self.engine.position_limit(),
                &mut self.engine.device,
                self.engine.pager_policy.contiguous_cap,
                Engine::pager_workspace(self.engine.prefill_width, Encoding::Fp16),
                true,
            )?;
        }
        if !self.engine.dense_covers(end) {
            return Err(format!(
                "cartridge dense FP16 cache cannot cover {end} requested rows (SWA/Full {:?})",
                self.engine.cache.capacities_now()
            )
            .into());
        }
        self.engine.reserve_token_tape(end)
    }

    pub fn prefill(&mut self, ids: &[u32]) -> Result<u32> {
        if ids.is_empty() || ids.iter().any(|&t| t as usize >= self.vocab()) {
            return Err("empty or invalid cartridge prefill IDs".into());
        }
        let end = self
            .position
            .checked_add(ids.len())
            .ok_or("cartridge position overflow")?;
        self.prepare(end)?;
        self.engine
            .prefill_with_lease(self.position, ids, true, None::<&fn() -> bool>)?;
        self.position = end;
        self.engine.next_token(end)
    }

    /// Runs greedy decoding from the already-predicted `first` token, using the active
    /// speculative drafter when attached. Leaves `eos` (or the final capped token)
    /// uncommitted at `self.position` so retained follow-ups can replay it, and returns
    /// whether `eos` was reached.
    pub fn generate_greedy(
        &mut self,
        first: u32,
        max: usize,
        eos: u32,
        mut on_token: impl FnMut(u32),
    ) -> Result<bool> {
        if first as usize >= self.vocab() {
            return Err("invalid selected token ID".into());
        }
        let cap = max.min(self.limit().saturating_sub(self.position));
        if cap == 0 {
            return Ok(false);
        }
        let mut sampler = Sampler::new(0.0, 1, 1.0, self.engine.model.softcap, 0);
        let mut session = Session {
            engine: &mut self.engine,
            eos,
            pos: self.position,
            pending: None,
            stats: Stats::default(),
        };
        session.generate(Some(first), cap, &mut sampler, |token| {
            on_token(token);
            true
        })?;
        self.position = session.pos;
        Ok(session.pending == Some(eos))
    }

    pub fn logits(&self) -> Result<Vec<f32>> {
        self.engine.logits()
    }

    pub fn read(&self, family: Family, rows: Range<usize>) -> Result<Planes> {
        if rows.start > rows.end
            || rows.end > self.position
            || (family == Family::Sliding && rows.start < self.position.saturating_sub(EXT))
        {
            return Err("cartridge read outside live rows".into());
        }
        let heads = self
            .slot_map()
            .into_iter()
            .filter(|&is_full| is_full == (family == Family::Full))
            .count()
            * NKV;
        let row_words = rows.len() * HD;
        let mut out = Planes {
            keys: vec![0; heads * row_words],
            values: vec![0; heads * row_words],
        };
        let dev = &self.engine.device;
        let src = match family {
            Family::Full => dev.full.buffer(),
            Family::Sliding => dev.swa.buffer(),
        };
        for (i, [kb, vb, cap]) in self.heads(family).enumerate() {
            transfer_ranges(rows.clone(), cap, |physical, logical| {
                let local = i * row_words + logical.start * HD..i * row_words + logical.end * HD;
                let words = physical.start * HD..physical.end * HD;
                dev.stream.memcpy_dtoh(
                    &src.slice(kb + words.start..kb + words.end),
                    &mut out.keys[local.clone()],
                )?;
                dev.stream.memcpy_dtoh(
                    &src.slice(vb + words.start..vb + words.end),
                    &mut out.values[local],
                )?;
                Ok(())
            })?;
        }
        dev.stream.synchronize()?;
        Ok(out)
    }

    pub fn read_conv(&self) -> Result<Vec<f32>> {
        self.engine.device.cartridge_conv()
    }

    fn heads(&self, family: Family) -> impl Iterator<Item = [usize; 3]> + '_ {
        (0..N_SLOT)
            .filter(move |&s| self.engine.cache.is_full(s) == (family == Family::Full))
            .flat_map(move |s| {
                let (k, v, cap) = self.engine.cache.slot(s);
                (0..NKV).map(move |g| {
                    let cap = cap as usize;
                    [k as usize + g * cap * HD, v as usize + g * cap * HD, cap]
                })
            })
    }

    /// Append a complete logical range. A failed source or copy resets the sequence;
    /// a partially written SWA ring cannot be rolled back by restoring just the tape.
    pub fn mount(
        &mut self,
        ids: &[u32],
        source_row: usize,
        tail: Option<(usize, Planes, Vec<f32>)>,
        mut full: impl FnMut(Range<usize>) -> Result<Planes>,
    ) -> Result<()> {
        if ids.is_empty() || ids.iter().any(|&t| t as usize >= self.vocab()) {
            return Err("empty or invalid cartridge mounted IDs".into());
        }
        let start = self.position;
        let end = start
            .checked_add(ids.len())
            .ok_or("cartridge position overflow")?;
        self.prepare(end)?;
        let local_tail = ids.len().saturating_sub(EXT);
        let result = (|| -> Result<()> {
            let mut i = 0;
            while i < ids.len() {
                let j = (i + (64 - (source_row + i) % 64)).min(ids.len());
                self.write(Family::Full, start + i..start + j, &full(i..j)?)?;
                i = j;
            }
            if let Some((from, state, conv)) = tail {
                if from != local_tail {
                    return Err("cartridge EOF tail does not match the mounted range".into());
                }
                self.write(Family::Sliding, start + from..end, &state)?;
                self.engine.device.cartridge_set_conv(&conv)?;
            } else {
                // Middle slices have no true SWA/conv image. Never read abandoned ring contents.
                let heads = self.heads(Family::Sliding).count();
                for i in (local_tail..ids.len()).step_by(64) {
                    let j = (i + 64).min(ids.len());
                    let words = heads * (j - i) * HD;
                    self.write(
                        Family::Sliding,
                        start + i..start + j,
                        &Planes {
                            keys: vec![0; words],
                            values: vec![0; words],
                        },
                    )?;
                }
                self.engine
                    .device
                    .cartridge_set_conv(&vec![0.; CONV_WORDS])?;
            }
            self.engine.set_tokens(start, ids)?;
            self.engine.device.stream.synchronize()?;
            Ok(())
        })();
        if let Err(err) = result {
            self.reset()?;
            return Err(err);
        }
        self.position = end;
        // IKV1 stores only target KV/conv state (a future IKV2 optional trailing section can
        // carry DFlash2's <=2047-row SWA ring for warm token-1 drafting). DFlash2's tagged SWA
        // ring can seek directly to `end` with empty history so question prefill and decode
        // keep drafting live; DSpark's global layer cannot and falls back to target-only decode.
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if self.engine.draft.is_some() && !self.engine.seek_draft_empty(end)? {
            self.engine
                .bypass_drafting("mounted cartridge without paired drafter history", false)?;
        }
        Ok(())
    }

    fn write(&mut self, family: Family, rows: Range<usize>, values: &Planes) -> Result<()> {
        let heads = self.heads(family).collect::<Vec<_>>();
        let row_words = rows.len() * HD;
        if values.keys.len() != heads.len() * row_words || values.values.len() != values.keys.len()
        {
            return Err("bad cartridge KV geometry".into());
        }
        let dev = &mut self.engine.device;
        let dst = match family {
            Family::Full => dev.full.buffer_mut(),
            Family::Sliding => dev.swa.buffer_mut(),
        };
        for (i, [kb, vb, cap]) in heads.into_iter().enumerate() {
            transfer_ranges(rows.clone(), cap, |physical, logical| {
                let local = i * row_words + logical.start * HD..i * row_words + logical.end * HD;
                let words = physical.start * HD..physical.end * HD;
                dev.stream.memcpy_htod(
                    &values.keys[local.clone()],
                    &mut dst.slice_mut(kb + words.start..kb + words.end),
                )?;
                dev.stream.memcpy_htod(
                    &values.values[local],
                    &mut dst.slice_mut(vb + words.start..vb + words.end),
                )?;
                Ok(())
            })?;
        }
        Ok(())
    }
}

fn transfer_ranges(
    rows: Range<usize>,
    capacity: usize,
    mut copy: impl FnMut(Range<usize>, Range<usize>) -> Result<()>,
) -> Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    let first = rows.start % capacity;
    let len = rows.len();
    debug_assert!(len <= capacity);
    let first_len = len.min(capacity - first);
    copy(first..first + first_len, 0..first_len)?;
    if first_len < len {
        copy(0..len - first_len, first_len..len)?;
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn splits_a_wrapped_ring_in_chronological_order() {
    let mut got = Vec::new();
    transfer_ranges(1021..1032, 1024, |physical, logical| {
        got.push((physical, logical));
        Ok(())
    })
    .unwrap();
    assert_eq!(got, [(1021..1024, 0..3), (0..8, 3..11)]);
}
