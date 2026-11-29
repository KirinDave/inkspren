// Dense W4 whole-step verification: one captured HIP graph replays the full
// model over a four-row chunk, with per-row geometry from a device-side
// WholeDecodeMeta table. The controller ([Verify]) owns the physical undo
// journal for the trial and its partial commits.

use super::{
    full_tau, whole_decode::step_meta, Arena, ArgPack, Argument, AttnArgs, CombineChunkArgs,
    EmbedArgs, FullAttentionArgs, GraphBuilder, KernelId, MoeArgs, NH, NKV, Result, Step,
    SPLIT_TARGET, Visit,
};
use crate::gpu::{
    device::whole_decode::VerifyKey,
    driver::{self, DevicePtr, DevicePtrMut, LaunchConfig, Stream},
    model::{EMBED_SET, EXT, HD},
    Engine, Sampler,
};
use rocmrc::hip::{result::HipError, sys};
use std::{ops::Range, ptr::NonNull, time::Instant};

pub(in crate::gpu) const WIDTH: usize = 4;

// A pre-launch capture or instantiate failure: nothing of the trial executed,
// the snapshot is restored and the stream is drained, so the controller may
// degrade to the whole B1 graph instead of treating this as a device fault.
#[derive(Debug)]
pub(in crate::gpu) struct CaptureUnavailable {
    source: String,
}

impl CaptureUnavailable {
    fn new(source: Box<dyn std::error::Error>) -> Self {
        Self { source: source.to_string() }
    }
}

impl std::fmt::Display for CaptureUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "W4 verify graph unavailable: {}", self.source)
    }
}

impl std::error::Error for CaptureUnavailable {}

fn words(address: u64) -> [u32; 2] {
    [address as u32, (address >> 32) as u32]
}

fn pointer_words(ptr: u64) -> [u32; 2] {
    words(ptr)
}

#[derive(Clone, Copy)]
pub(super) struct LiveInputs {
    metadata: u64,
    proposals: u64,
    table: u64,
}

impl LiveInputs {
    pub(super) fn meta_at(self, row: usize) -> [u32; 2] {
        words(self.metadata + (row * 32) as u64)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PackProposal {
    source: [u32; 2],
    proposals: [u32; 2],
    receipt: [u32; 2],
    root: u32,
    eos: u32,
    width: u32,
    vocab: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct CollectProposal {
    receipt: [u32; 2],
    pos: u32,
    width: u32,
}
unsafe impl Argument for PackProposal {}
unsafe impl Argument for CollectProposal {}
const _: () = assert!(size_of::<PackProposal>() == 40 && size_of::<CollectProposal>() == 16);

#[derive(Clone, Copy)]
#[repr(C)]
struct LiveEmbed {
    embed: EmbedArgs,
    metadata: [u32; 2],
    proposals: [u32; 2],
    table: [u32; 2],
}

#[derive(Clone, Copy)]
#[repr(C)]
struct LiveAttention {
    attn: AttnArgs,
    arena_base: u32,
    arena_stride: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct LiveSliding {
    chunk: LiveAttention,
    kv_stage_off: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct LiveCombine {
    part_off: u32,
    gate_off: u32,
    out_off: u32,
    arena_base: u32,
    arena_stride: u32,
}

// C layouts of initialized, four-byte aligned scalar fields only.
unsafe impl Argument for LiveEmbed {}
unsafe impl Argument for LiveAttention {}
unsafe impl Argument for LiveSliding {}
unsafe impl Argument for LiveCombine {}
const _: () = assert!(size_of::<LiveEmbed>() == 56);
const _: () = assert!(size_of::<LiveAttention>() == 144);
const _: () = assert!(size_of::<LiveSliding>() == 148);
const _: () = assert!(size_of::<LiveCombine>() == 20);

impl From<&FullAttentionArgs> for LiveAttention {
    fn from(arg: &FullAttentionArgs) -> Self {
        Self {
            attn: arg.attn,
            arena_base: arg.arena_base,
            arena_stride: arg.arena_stride,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HeadArgs {
    weight: [u32; 2],
    row_bytes: u32,
    rows: u32,
    k: u32,
    input: u32,
    stride: u32,
    logits: u32,
    extra_logits: u32,
    width: u32,
}
unsafe impl Argument for HeadArgs {}
const _: () = assert!(size_of::<HeadArgs>() == 40);

// Use only the arena after the four live rows and before the usual logits tail.
fn q5_extra_logits(stride: u32, rows: u32, tail: u32) -> Option<u32> {
    let extra = stride.checked_mul(WIDTH as u32)?;
    let end = extra.checked_add(rows.checked_mul(WIDTH as u32 - 1)?)?;
    (end <= tail).then_some(extra)
}

impl Step<'_> {
    fn verify_head_scratch(&self, width: usize) -> Option<u32> {
        if self.verify_live.is_none()
            || width != WIDTH
            || self.model.output.ty != crate::gguf::T_Q5_K
            || !self.device.can_capture_whole_decode()
        {
            return None;
        }
        q5_extra_logits(self.ar.stride, self.model.output.rows, self.ar.logits)
    }

    pub(super) fn verify_head_batch(
        &mut self,
        positions: Range<usize>,
        states: &[usize],
    ) -> Result<bool> {
        let Some(extra) = self.verify_head_scratch(positions.len()) else {
            return Ok(false);
        };
        // Tapped verification has already mixed the same normalized head inputs.
        if self.draft_rows == 0 {
            self.mix_head(0..WIDTH, states)?;
        }
        let ar = self.ar;
        let head = &self.model.output;
        let rows = head.rows;
        self.go_in(
            KernelId::VerifyQ5Head,
            &HeadArgs {
                weight: words(head.off),
                row_bytes: head.row_bytes,
                rows,
                k: head.k,
                input: ar.fout,
                stride: ar.stride,
                logits: ar.logits,
                extra_logits: extra,
                width: WIDTH as u32,
            },
            ((rows as usize).div_ceil(8), 1, 1),
            128,
            0..ar.allocation_words(),
            4 * 256 * 4,
        )?;
        let last = positions.end - 1;
        for pos in positions {
            let row = (last - pos) as u32;
            let logits = if row == 0 { ar.logits } else { extra + (row - 1) * rows };
            self.write_argmax(pos, logits)?;
        }
        Ok(true)
    }

    // Caller has already reserved the physical KV/tape range and saved the transaction.
    pub(in crate::gpu) fn verify_graph(
        &mut self,
        pos: usize,
        rows: NonNull<i32>,
        root: u32,
        eos: u32,
        key: VerifyKey,
    ) -> Result<()> {
        let stream = self.device.stream.clone();
        stream.context().bind_to_thread()?;
        let metadata: [[u32; 8]; WIDTH] =
            std::array::from_fn(|i| step_meta(pos + i, full_tau(self.model, pos + i)));
        let (receipt, rebuild) = {
            let verify = self.device.whole_decode.verify.as_mut().unwrap();
            stream.memcpy_htod(metadata.as_flattened(), &mut verify.metadata)?;
            let live = LiveInputs {
                metadata: driver::address(verify.metadata.device_ptr(&stream).0),
                proposals: driver::address(verify.proposals.device_ptr(&stream).0),
                table: driver::address(verify.table.device_ptr(&stream).0),
            };
            self.verify_live = Some(live);
            let receipt = words(driver::address(verify.receipt.device_ptr(&stream).0));
            let rebuild = !verify.graph.as_ref().is_some_and(|(old, _)| *old == key);
            (receipt, rebuild)
        };
        self.verifier_prefix = key.journal;
        // The producer and this copy are sequential on the target stream. The captured
        // graph only sees the stable proposal buffer, never the producer's allocation.
        self.go(
            KernelId::VerifyPack,
            &PackProposal {
                source: words(rows.as_ptr() as u64),
                proposals: words(self.verify_live.unwrap().proposals),
                receipt,
                root,
                eos,
                width: WIDTH as u32,
                vocab: self.model.n_vocab as u32,
            },
            (1, 1, 1),
            1,
        )?;
        if rebuild {
            let head = if key.sampled {
                "sampled-lazy"
            } else if self.verify_head_scratch(WIDTH).is_some() {
                "batched-q5"
            } else {
                "scalar"
            };
            let started = Instant::now();
            let captured = GraphBuilder::capture(&stream, || {
                self.prefill_body(0, WIDTH, false, None, None, !key.sampled)
            })
            .and_then(|builder| {
                let nodes = builder.node_count();
                builder
                    .finish((0, MoeArgs::default()), 0)
                    .map(|graph| (nodes, graph))
            });
            match captured {
                Ok((nodes, graph)) => {
                    let verify = self.device.whole_decode.verify.as_mut().unwrap();
                    verify.graph = Some((key, graph));
                    verify.builds += 1;
                    eprintln!(
                        "[inkling] whole W4 HIP graph: taps={} sampled={} nodes={nodes} build_ms={:.3} head={head}",
                        key.tapped, key.sampled, started.elapsed().as_secs_f64() * 1000.
                    );
                }
                Err(error) => {
                    // Nothing of this graph executed: body launches were held
                    // by the (now ended) capture, instantiate precedes launch.
                    return Err(Box::new(CaptureUnavailable::new(error)));
                }
            }
        }
        {
            let verify = self.device.whole_decode.verify.as_mut().unwrap();
            verify.graph.as_ref().unwrap().1.launch()?;
            verify.replays += 1;
        }
        if key.sampled {
            return Ok(());
        }
        self.go(
            KernelId::VerifyCollect,
            &CollectProposal {
                receipt,
                pos: pos as u32,
                width: WIDTH as u32,
            },
            (1, 1, 1),
            32,
        )
    }

    pub(super) fn verify_embed(&mut self, row: usize, live: LiveInputs) -> Result<()> {
        self.weight = EMBED_SET;
        let args = LiveEmbed {
            embed: EmbedArgs {
                emb_lo: 0,
                emb_hi: 0,
                row_bytes: self.model.tok_embd.row_bytes,
                norm_off: self.model.tok_norm,
                out0: Arena::vec(0),
                out1: Arena::vec(0),
                tok_index: row as u32,
                eps: self.model.eps,
            },
            metadata: live.meta_at(0),
            proposals: words(live.proposals),
            table: words(live.table),
        };
        self.go(KernelId::VerifyEmbed, &args, (1, 1, 1), 256)
    }

    fn go_verify<T: Argument>(
        &mut self,
        name: KernelId,
        arg: &T,
        grid: (usize, usize, usize),
        arenas: Range<usize>,
        ring: bool,
    ) -> Result<()> {
        let packed = ArgPack::with_verify(
            arg,
            self.verify_live.unwrap().meta_at(0),
            ring,
            self.verifier_prefix,
        );
        self.go_packed(name, &packed, grid, 128, arenas, 0)
    }

    pub(super) fn verify_prepare_full(
        &mut self,
        args: &FullAttentionArgs,
        arenas: Range<usize>,
    ) -> Result<()> {
        self.go_verify(
            KernelId::VerifyFullKvPrepare,
            &LiveAttention::from(args),
            (WIDTH, 1, NKV),
            arenas,
            false,
        )
    }

    pub(super) fn verify_attention(
        &mut self,
        positions: Range<usize>,
        visit: Visit,
        arenas: Range<usize>,
        combine: &CombineChunkArgs,
        swa: bool,
        kv_prepared: bool,
    ) -> Result<()> {
        assert_eq!(positions, 0..WIDTH);
        let args = LiveAttention::from(&self.full_attention_args(
            positions,
            visit,
            combine.arena_base,
            combine.arena_stride,
        ));
        let queries = (WIDTH, SPLIT_TARGET, NKV);
        if swa {
            let args = LiveSliding {
                chunk: args,
                kv_stage_off: self.ar.act,
            };
            self.go_verify(
                KernelId::VerifySwaKvPrepare,
                &args,
                (WIDTH, 1, NKV),
                arenas.clone(),
                true,
            )?;
            self.go_verify(
                KernelId::VerifySwaAttn,
                &args,
                queries,
                arenas.clone(),
                true,
            )?;
            self.go_verify(
                KernelId::VerifySwaKvCommit,
                &args,
                (WIDTH, 1, NKV),
                arenas,
                true,
            )
        } else {
            if !kv_prepared {
                self.go_verify(
                    KernelId::VerifyFullKvPrepare,
                    &args,
                    (WIDTH, 1, NKV),
                    arenas.clone(),
                    false,
                )?;
            }
            self.go_verify(KernelId::VerifyFullAttn, &args, queries, arenas, false)
        }
    }

    pub(super) fn verify_combine(
        &mut self,
        combine: &CombineChunkArgs,
        tokens: usize,
        arenas: Range<usize>,
        swa: bool,
    ) -> Result<()> {
        let args = LiveCombine {
            part_off: combine.part_off,
            gate_off: combine.gate_off,
            out_off: combine.out_off,
            arena_base: combine.arena_base,
            arena_stride: combine.arena_stride,
        };
        self.go_verify(
            KernelId::VerifyAttnCombine,
            &args,
            (tokens, NH, 1),
            arenas,
            swa,
        )
    }
}

/// Controller for the dense W4 whole-step verify graph. `check` saves the
/// physical undo journal, runs the trial from the producer's device rows and
/// restores the snapshot before propagating any error; `commit` turns the
/// trial into `keep` accepted rows (0 restores).
pub(in crate::gpu) struct Verify {
    undo: Undo,
}

impl Verify {
    pub(in crate::gpu) fn new(e: &mut Engine) -> Result<Self> {
        // A captured graph bakes the journal row0 pointer of the Verify that
        // captured it; drop a possibly-stale executable before allocating a
        // fresh journal. `release_verify` remains the controller's orderly path.
        e.device.drop_verify_graph()?;
        e.device.load_speculation()?;
        e.device.load_verify_graph(&e.model, WIDTH)?;
        let cs_words = e.device.speculation_cs().len();
        let undo = Undo::new(&e.device.stream, &e.cache, cs_words)?;
        Ok(Self { undo })
    }

    #[cfg(feature = "serve")]
    pub(in crate::gpu) fn for_sequence(e: &Engine, cache: &super::super::Geometry) -> Result<Self> {
        Ok(Self { undo: Undo::new(&e.device.stream, cache, e.device.sequence_fixed_bytes(0) / size_of::<f32>())? })
    }

    #[cfg(feature = "serve")]
    pub(in crate::gpu) fn sequence_bytes(e: &Engine) -> usize {
        let [swa, full] = e.cache.prefix_planes(0, 0);
        let cs = e.device.sequence_fixed_bytes(0);
        (swa.heads + full.heads) * WIDTH * HD * size_of::<u16>() + cs + cs / 3
            + (WIDTH + 1) * size_of::<i32>()
    }

    pub(in crate::gpu) fn check(
        &mut self,
        e: &mut Engine,
        pos: usize,
        root: u32,
        eos: u32,
        rows: NonNull<i32>,
        sampled: bool,
    ) -> Result<[u32; 12]> {
        guards(e, pos)?;
        self.undo.save(e, pos, WIDTH)?;
        match self.trial(e, pos, root, eos, rows, sampled) {
            Ok(receipt) => Ok(receipt),
            Err(error) => {
                // Pre-submit rollback: the target state returns to `pos`
                // (synchronized) before the caller sees the error.
                self.undo.restore(e, pos, WIDTH)?;
                Err(error)
            }
        }
    }

    // The tapped trunk left the exact f32 head inputs in reverse chronological
    // arena rows. Use the normal output projection, pinned readback and sampler.
    pub(in crate::gpu) fn sample_row(e: &mut Engine, row: usize, sampler: &mut Sampler) -> Result<u32> {
        let ar = e.arena;
        let row = WIDTH - 1 - row;
        let mut step = Step::new(&e.model, &mut e.device, &e.cache, ar, e.prefill);
        step.weight = super::OUTPUT_SET;
        step.device.bind(step.model, step.weight)?;
        step.project_mixed_head(ar.rows(row..row + 1).start as u32 + ar.fout)?;
        e.sample(sampler)
    }

    pub(in crate::gpu) fn commit_selected(&mut self, e: &mut Engine, pos: usize, keep: usize, correction: Option<u32>) -> Result<()> {
        self.commit(e, pos, keep)?;
        if let Some(id) = correction {
            e.set_tokens(pos + keep, &[id])?;
        }
        Ok(())
    }

    pub(in crate::gpu) fn commit(&mut self, e: &mut Engine, pos: usize, keep: usize) -> Result<()> {
        match keep {
            0 => self.undo.restore(e, pos, WIDTH),
            WIDTH => Ok(()),
            _ if (1..WIDTH).contains(&keep) => self.undo.commit_suffix(e, pos, WIDTH, keep),
            _ => Err(format!("invalid W4 verify keep={keep}").into()),
        }
    }

    fn trial(
        &mut self,
        e: &mut Engine,
        pos: usize,
        root: u32,
        eos: u32,
        rows: NonNull<i32>,
        sampled: bool,
    ) -> Result<[u32; 12]> {
        let stream = e.device.stream.clone();
        let (ptr, _write) = self.undo.row0.as_mut().unwrap().device_ptr_mut(&stream);
        let [lo, hi] = pointer_words(ptr as u64);
        let arena = e.device.prefill_geometry(e.arena, e.prefill_width).0;
        let tapped = e.device.draft_capacity().is_some();
        let mut step = Step::new(&e.model, &mut e.device, &e.cache, arena, e.prefill);
        if tapped {
            step.enable_draft_taps(WIDTH);
        }
        assert!(!sampled || tapped);
        step.verify_graph(pos, rows, root, eos, VerifyKey { journal: [lo, hi, 0], tapped, sampled })?;
        let receipt = &e.device.whole_decode.verify.as_ref().unwrap().receipt;
        let words = if sampled { 8 } else { 12 };
        let mut result = [0; 12];
        result[..words].copy_from_slice(&stream.clone_dtoh(&receipt.slice(..words))?);
        e.device.check_experts()?;
        Ok(result)
    }
}

fn guards(e: &Engine, pos: usize) -> Result<()> {
    if !e.device.can_capture_whole_decode() || !e.prefill.is_fast() || !e.device.patch_plan().is_empty() {
        return Err("W4 verify needs the fast native whole-capture device".into());
    }
    if !e.dense_covers(pos + WIDTH) {
        return Err("W4 verify window exceeds dense coverage".into());
    }
    if pos % EXT + WIDTH > e.cache.capacities_now()[0] {
        return Err("W4 verify window intersects the SWA wrap".into());
    }
    if pos + WIDTH >= e.device.toks.len() {
        return Err("W4 verify window exceeds the token tape".into());
    }
    Ok(())
}

// Bounded physical undo for one W4 trial: the SWA and full KV planes of the
// window, the speculation conv state, the token tape and the row0 journal the
// captured graph writes its first-row conv inputs into.
struct Undo {
    swa: driver::Buffer<u16>,
    full: Option<driver::Buffer<u16>>,
    cs: driver::Buffer<f32>,
    toks: driver::Buffer<i32>,
    row0: Option<driver::Buffer<f32>>,
    width: usize,
}

impl Undo {
    fn new(stream: &std::sync::Arc<driver::Stream>, cache: &super::super::Geometry, cs_words: usize) -> Result<Self> {
        let [swa, full] = cache.prefix_planes(0, 0);
        Ok(Self {
            swa: stream.alloc_zeros(swa.heads * WIDTH * HD)?,
            full: Some(stream.alloc_zeros(full.heads * WIDTH * HD)?),
            cs: stream.alloc_zeros(cs_words)?,
            row0: Some(stream.alloc_zeros(cs_words / 3)?),
            toks: stream.alloc_zeros(WIDTH + 1)?,
            width: WIDTH,
        })
    }

    fn save(&mut self, e: &mut Engine, pos: usize, n: usize) -> Result<()> {
        let stream = e.device.stream.clone();
        let plane = e.cache.prefix_planes(0, 0)[0];
        pitched(
            &stream,
            e.device.swa.buffer(),
            pos % EXT * HD,
            plane.pitch,
            &mut self.swa,
            0,
            self.width * HD,
            n * HD,
            plane.heads,
        )?;
        stream.memcpy_dtod(e.device.speculation_cs(), &mut self.cs)?;
        stream.memcpy_dtod(
            &e.device.toks.slice(pos..=pos + n),
            &mut self.toks.slice_mut(..=n),
        )?;
        if let Some(full) = &mut self.full {
            let p = e.cache.prefix_planes(0, 0)[1];
            pitched(
                &stream,
                e.device.full.buffer(),
                pos * HD,
                p.pitch,
                full,
                0,
                self.width * HD,
                n * HD,
                p.heads,
            )?;
        }
        Ok(())
    }

    fn restore(&self, e: &mut Engine, pos: usize, n: usize) -> Result<()> {
        let stream = e.device.stream.clone();
        let plane = e.cache.prefix_planes(0, 0)[0];
        pitched(
            &stream,
            &self.swa,
            0,
            self.width * HD,
            e.device.swa.buffer_mut(),
            pos % EXT * HD,
            plane.pitch,
            n * HD,
            plane.heads,
        )?;
        stream.memcpy_dtod(&self.cs, e.device.speculation_cs())?;
        stream.memcpy_dtod(
            &self.toks.slice(..=n),
            &mut e.device.toks.slice_mut(pos..=pos + n),
        )?;
        self.restore_full(e, pos, n, 0)?;
        stream.synchronize()?;
        Ok(())
    }

    fn restore_full(&self, e: &mut Engine, pos: usize, rows: usize, keep: usize) -> Result<()> {
        let Some(full) = &self.full else {
            return Ok(());
        };
        let p = e.cache.prefix_planes(0, 0)[1];
        pitched(
            &e.device.stream,
            full,
            keep * HD,
            self.width * HD,
            e.device.full.buffer_mut(),
            (pos + keep) * HD,
            p.pitch,
            (rows - keep) * HD,
            p.heads,
        )?;
        Ok(())
    }

    // Partial commit: rewind the live conv state to `keep` accepted rows via
    // the journal, then restore only the rejected KV/tape suffix.
    fn commit_suffix(&self, e: &mut Engine, pos: usize, rows: usize, keep: usize) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Restore([u32; 4]);
        unsafe impl Argument for Restore {}
        assert!((1..rows).contains(&keep));
        let stream = e.device.stream.clone();
        let channels = self.cs.len() / 3;
        let (original, _read) = self.cs.device_ptr(&stream);
        let (row0, _journal) = self.row0.as_ref().unwrap().device_ptr(&stream);
        let [o_lo, o_hi] = pointer_words(original as u64);
        let [j_lo, j_hi] = pointer_words(row0 as u64);
        let args = ArgPack::with_prefix(
            &Restore([channels as u32, o_lo, o_hi, rows as u32]),
            [j_lo, j_hi, keep as u32],
        );
        e.device.dispatch(
            KernelId::CommitConvPrefix,
            &args,
            LaunchConfig {
                grid_dim: (channels.div_ceil(256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            },
            0,
            false,
            0..1,
        )?;
        let plane = e.cache.prefix_planes(0, 0)[0];
        pitched(
            &stream,
            &self.swa,
            keep * HD,
            self.width * HD,
            e.device.swa.buffer_mut(),
            ((pos % EXT) + keep) * HD,
            plane.pitch,
            (rows - keep) * HD,
            plane.heads,
        )?;
        // The accepted inputs and their pending correction are already in the live tape.
        stream.memcpy_dtod(
            &self.toks.slice(keep + 1..=rows),
            &mut e.device.toks.slice_mut(pos + keep + 1..=pos + rows),
        )?;
        self.restore_full(e, pos, rows, keep)
    }
}

#[allow(clippy::too_many_arguments)]
fn pitched(
    stream: &Stream,
    src: &driver::Buffer<u16>,
    src_at: usize,
    src_pitch: usize,
    dst: &mut driver::Buffer<u16>,
    dst_at: usize,
    dst_pitch: usize,
    width: usize,
    planes: usize,
) -> Result<()> {
    assert!(src_at + (planes - 1) * src_pitch + width <= src.len());
    assert!(dst_at + (planes - 1) * dst_pitch + width <= dst.len());
    let (src, _read) = src.device_ptr(stream);
    let (dst, _write) = dst.device_ptr_mut(stream);
    // The copied byte rectangles are within owned buffers on this stream.
    let status = unsafe {
        sys::hipMemcpy2DAsync(
            dst.cast::<u16>().add(dst_at).cast(),
            dst_pitch * 2,
            src.cast::<u16>().add(src_at).cast(),
            src_pitch * 2,
            width * 2,
            planes,
            sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
            stream.hip_stream(),
        )
    };
    if status != sys::hipError_t::hipSuccess {
        return Err(HipError(status).into());
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn q5_logits_fit_between_live_rows_and_the_tail() {
    let stride = 131_072;
    let rows = 201_024;
    let extra = stride * WIDTH as u32;
    let end = extra + rows * (WIDTH as u32 - 1);
    assert_eq!(q5_extra_logits(stride, rows, end), Some(extra));
    assert_eq!(q5_extra_logits(stride, rows, end - 1), None);
    assert_eq!(q5_extra_logits(u32::MAX, rows, u32::MAX), None);
}
