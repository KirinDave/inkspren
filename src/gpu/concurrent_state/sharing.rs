//! Explicit local device fork. Mutable branches never expose their compact tail as dense `Live`.
use super::{Engine, Live, Stats};
use crate::gpu::abi::{AttnArgs, SharedAttentionArgs};
use crate::gpu::cache::Encoding;
use crate::gpu::driver::{Buffer, Stream};
use crate::gpu::{schedule::Step, Guidance};
use crate::Result;
use std::sync::Arc;

mod witness;

pub(in crate::gpu) struct Master {
    seed: Live,
    stream: Arc<Stream>,
    guidance: Guidance,
}

impl Master {
    pub(in crate::gpu) fn bank(&self, sliding: bool) -> &Buffer<u16> {
        self.seed.buffers.history_bank(sliding)
    }

    pub(in crate::gpu) fn attention_args(
        &self,
        mut private_tail: AttnArgs,
        slot: usize,
    ) -> SharedAttentionArgs {
        let seam = self.seed.pos as u32;
        private_tail.idx0 = seam;
        let (master_k_base, master_v_base, master_cap) = self.seed.cache.slot(slot);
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
    seed_d2d: usize,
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
        if !Arc::ptr_eq(&self.master.stream, &engine.device.stream)
            || self.master.guidance != engine.guidance()
            || self.live.pos >= self.end
        {
            return Err("shared branch used outside its engine or reserved tail".into());
        }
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

fn fork(
    engine: &Engine,
    seed: Live,
    expected: &[u32],
    tail_rows: [usize; 2],
    budget_bytes: usize,
) -> Result<[Branch; 2]> {
    if seed.pager.is_some()
        || seed.cache.encoding() != Encoding::Fp16
        || seed.pending.is_some()
        || seed.pos == 0
        || seed.pos != expected.len()
        || !seed.cache.has_prefix_room(seed.pos)
    {
        return Err("a fork needs a nonempty committed dense FP16 prefix".into());
    }
    if tail_rows.contains(&0)
        || tail_rows
            .iter()
            .any(|&n| n > engine.position_limit().saturating_sub(seed.pos))
    {
        return Err("shared branch tail exceeds its context limit".into());
    }
    let geometries = tail_rows.map(|n| seed.cache.private_tail_geometry(n));
    if geometries
        .iter()
        .flat_map(|g| g.allocation())
        .any(|words| u32::try_from(words).is_err())
    {
        return Err("private history exceeds the native row-address limit".into());
    }
    let charges = std::array::from_fn::<_, 2, _>(|i| {
        geometries[i].allocation().iter().sum::<usize>() * size_of::<u16>()
            + engine
                .device
                .sequence_fixed_bytes(seed.pos + tail_rows[i] + 1)
    });
    if seed
        .buffers
        .bytes()
        .checked_add(charges[0])
        .and_then(|n| n.checked_add(charges[1]))
        .is_none_or(|n| n > budget_bytes)
    {
        return Err("shared master and two private tails exceed the device byte budget".into());
    }
    let stream = &engine.device.stream;
    let tape = stream.clone_dtoh(&seed.buffers.history_tape().slice(..seed.pos))?;
    if !tape
        .iter()
        .map(|&id| id as u32)
        .eq(expected.iter().copied())
    {
        return Err("shared master tape does not match the authorized prefix".into());
    }
    let master = Arc::new(Master {
        seed,
        stream: Arc::clone(stream),
        guidance: engine.guidance(),
    });
    let mut geometries = geometries.into_iter().zip(tail_rows);
    let mut allocate = || -> Result<Branch> {
        let (cache, rows) = geometries.next().unwrap();
        let pos = master.seed.pos;
        let end = pos + rows;
        let mut buffers = engine.device.new_sequence(cache.allocation(), end + 1)?;
        let seed_d2d = buffers.seed_history_branch(&engine.device, &master.seed.buffers, pos)?;
        Ok(Branch {
            live: Live {
                cache,
                pager: None,
                buffers,
                pos,
                pending: None,
                stats: Stats::default(),
            },
            master: Arc::clone(&master),
            end,
            seed_d2d,
        })
    };
    let branches = [allocate()?, allocate()?];
    stream.synchronize()?;
    Ok(branches)
}
