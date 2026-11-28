//! One caller, one engine and immutable device history shared by two bounded tails.
use super::{Engine, Live, Stats};
use crate::gpu::abi::{AttnArgs, SharedAttentionArgs};
use crate::gpu::cache::Encoding;
use crate::gpu::driver::Buffer;
use crate::gpu::schedule::Step;
use crate::Result;
use std::{num::NonZeroUsize, sync::Arc, time::Instant};

#[cfg(test)]
mod witness;

pub(in crate::gpu) struct Master(Live);

impl Master {
    pub(in crate::gpu) fn bank(&self, sliding: bool) -> &Buffer<u16> {
        self.0.buffers.history_bank(sliding)
    }

    pub(in crate::gpu) fn attention_args(
        &self,
        mut private_tail: AttnArgs,
        slot: usize,
    ) -> SharedAttentionArgs {
        let seam = self.0.pos as u32;
        private_tail.idx0 = seam;
        let (master_k_base, master_v_base, master_cap) = self.0.cache.slot(slot);
        SharedAttentionArgs {
            private_tail,
            seam,
            master_k_base,
            master_v_base,
            master_cap,
        }
    }
}

struct Branch {
    live: Live,
    master: Arc<Master>,
    end: usize,
}

impl Branch {
    fn step(
        &mut self,
        engine: &mut Engine,
        eos: u32,
        id: u32,
        emit: bool,
        generation: bool,
    ) -> Result<()> {
        let master = &self.master;
        engine.with_live(&mut self.live, eos, |s| {
            let pos = s.pos;
            let e = &mut s.engine;
            e.set_tokens(pos, &[id])?;
            let arena = e.device.prefill_geometry(e.arena, e.prefill_width).0;
            let mut step = Step::new(&e.model, &mut e.device, &e.cache, arena, e.prefill);
            step.use_shared_history(master);
            step.decode(pos, id, emit, emit, generation)?;
            s.pos += 1;
            s.pending = if emit {
                Some(e.next_token(s.pos)?)
            } else {
                None
            };
            Ok(())
        })
    }
}

#[derive(Clone, Copy)]
pub(in crate::gpu) enum Side {
    A = 0,
    B = 1,
}

impl Side {
    pub(in crate::gpu) const BOTH: [Self; 2] = [Self::A, Self::B];
}

pub(in crate::gpu) struct Limits {
    pub tail_rows: [NonZeroUsize; 2],
    pub device_bytes: NonZeroUsize,
}

fn branch_ends(seam: usize, rows: [usize; 2], limit: usize) -> Result<[usize; 2]> {
    let [Some(a), Some(b)] = rows.map(|rows| seam.checked_add(rows).filter(|&end| end <= limit))
    else {
        return Err("fork-exact prefix and tail limits exceed the context".into());
    };
    if seam == 0 {
        return Err("fork-exact requires a nonempty prefix".into());
    }
    Ok([a, b])
}

pub(in crate::gpu) struct Fork<'e> {
    engine: &'e mut Engine,
    slots: [Option<Branch>; 2],
    eos: u32,
}

impl Fork<'_> {
    fn active(&self, side: Side) -> Result<&Branch> {
        self.slots[side as usize]
            .as_ref()
            .ok_or_else(|| "fork branch has retired".into())
    }

    pub(in crate::gpu) fn start(&mut self, side: Side, suffix: &[u32]) -> Result<()> {
        let b = self.active(side)?;
        if b.live.pos != b.master.0.pos {
            return Err("fork branch already started".into());
        }
        if suffix.is_empty() || suffix.len() > b.end - b.live.pos {
            return Err("fork branch suffix does not fit its reserved tail".into());
        }
        if suffix
            .iter()
            .any(|&id| id as usize >= self.engine.model.n_vocab)
        {
            return Err("fork branch suffix has an invalid token ID".into());
        }
        for (i, &id) in suffix.iter().enumerate() {
            self.step(side, id, i + 1 == suffix.len(), false)?;
        }
        Ok(())
    }

    /// Read the selected ID without forwarding it. At a cap, the caller can retire it unforwarded.
    pub(in crate::gpu) fn selected(&self, side: Side) -> Result<u32> {
        self.active(side)?
            .live
            .pending
            .ok_or_else(|| "fork branch has not started".into())
    }

    pub(in crate::gpu) fn advance(&mut self, side: Side) -> Result<()> {
        let id = self.selected(side)?;
        if id == self.eos || self.active(side)?.live.pos == self.active(side)?.end {
            return Err("fork branch is at EOS or its reserved tail limit".into());
        }
        self.step(side, id, true, true)
    }

    pub(in crate::gpu) fn retire(&mut self, side: Side) {
        self.slots[side as usize] = None;
    }

    fn step(&mut self, side: Side, id: u32, emit: bool, generation: bool) -> Result<()> {
        let result = self.slots[side as usize].as_mut().unwrap().step(
            self.engine,
            self.eos,
            id,
            emit,
            generation,
        );
        if result.is_err() {
            // The failing forward may have already written a subset of visits.
            self.retire(side);
        }
        result
    }
}

impl Engine {
    pub(in crate::gpu) fn fork_exact(
        &mut self,
        prefix: &[u32],
        eos: u32,
        limits: Limits,
    ) -> Result<Fork<'_>> {
        if self.cache.encoding() != Encoding::Fp16
            || !self.device.uses_native_iq3_prefill()
            || !self.prefill.is_fast()
        {
            return Err("fork-exact requires native Fast IQ3 with FP16 history".into());
        }
        let seam = prefix.len();
        let rows = limits.tail_rows.map(NonZeroUsize::get);
        let backend_limit = self.position_limit();
        let limit = super::super::model::context_length(&self.model.g)?
            .map_or(backend_limit, |model_limit| model_limit.min(backend_limit));
        let ends = branch_ends(seam, rows, limit)?;
        let extent = [seam, rows[0], rows[1]];
        let tape = [seam, ends[0], ends[1]].map(|n| n + 1);
        let [seed_cache, cache_a, cache_b] = extent.map(|n| self.cache.private_tail_geometry(n));
        let allocation = [
            seed_cache.allocation(),
            cache_a.allocation(),
            cache_b.allocation(),
        ];
        if allocation
            .iter()
            .flatten()
            .any(|&words| u32::try_from(words).is_err())
        {
            return Err("fork-exact exceeds the native row-address limit".into());
        }
        let bytes = allocation.iter().flatten().sum::<usize>() * size_of::<u16>()
            + tape
                .iter()
                .map(|&tokens| self.device.sequence_fixed_bytes(tokens))
                .sum::<usize>();
        if bytes > limits.device_bytes.get() {
            return Err(format!(
                "fork-exact needs {bytes} bytes, exceeding its device-state budget"
            )
            .into());
        }
        self.device.enter_sequence_mode()?;
        let mut seed = Live {
            cache: seed_cache,
            pager: None,
            buffers: self.device.new_sequence(allocation[0], tape[0])?,
            pos: 0,
            pending: None,
            stats: Stats::default(),
        };
        self.with_live(&mut seed, eos, |s| -> Result<()> {
            let started = Instant::now();
            assert!(s.prefill_range(0, prefix, false, None::<&fn() -> bool>)?);
            s.commit_prefill(seam, seam, started);
            Ok(())
        })?;
        let stream = &self.device.stream;
        let authoritative = stream.clone_dtoh(&seed.buffers.history_tape().slice(..seam))?;
        if !authoritative
            .iter()
            .map(|&id| id as u32)
            .eq(prefix.iter().copied())
        {
            return Err("fork-exact master tape does not match the canonical prefix".into());
        }
        let master = Arc::new(Master(seed));
        let make_branch = |cache, index: usize| -> Result<Option<Branch>> {
            let mut buffers = self
                .device
                .new_sequence(allocation[index + 1], tape[index + 1])?;
            buffers.seed_history_branch(&self.device, &master.0.buffers, seam)?;
            Ok(Some(Branch {
                live: Live {
                    cache,
                    pager: None,
                    buffers,
                    pos: seam,
                    pending: None,
                    stats: Stats::default(),
                },
                master: Arc::clone(&master),
                end: ends[index],
            }))
        };
        let slots = [make_branch(cache_a, 0)?, make_branch(cache_b, 1)?];
        stream.synchronize()?;
        Ok(Fork {
            engine: self,
            slots,
            eos,
        })
    }
}

#[cfg(test)]
#[test]
fn fork_positions_use_context_limit_without_wrapping() {
    assert_eq!(
        branch_ends(48_000, [64, 40_000], 88_000).unwrap(),
        [48_064, 88_000]
    );
    assert!(branch_ends(48_000, [64, 40_000], 87_999).is_err());
    assert!(branch_ends(1, [1, usize::MAX], usize::MAX).is_err());
    assert!(branch_ends(0, [1, 1], 2).is_err());
}
