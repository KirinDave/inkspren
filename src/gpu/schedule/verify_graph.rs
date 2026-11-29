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
    driver::{self, DevicePtr, DevicePtrMut, LaunchConfig, Stream},
    model::{EMBED_SET, EXT, HD},
    Engine, Sampler,
};
use rocmrc::hip::{result::HipError, sys};
use std::{ops::Range, ptr::NonNull, time::Instant};

pub(in crate::gpu) const WIDTH: usize = 4;
pub(in crate::gpu) const DETECTOR: usize = 8 + WIDTH;
pub(in crate::gpu) const RECEIPT_WORDS: usize = DETECTOR + 1 + 3 * WIDTH;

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
    head: VerifyHead,
    pub(super) stock_loop: bool,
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

#[derive(Clone, Copy, PartialEq, Eq)]
struct HeadLogits {
    first: u32,
    extra: u32,
    rows: u32,
}

impl HeadLogits {
    fn new(ar: Arena, rows: u32) -> Option<Self> {
        // Borrow only the space after the four live activation rows and before
        // the normal logits tail. This allocation is already owned by the arena.
        let extra = q5_extra_logits(ar.stride, rows, ar.logits)?;
        Some(Self { first: ar.logits, extra, rows })
    }

    fn at(self, chronological_row: usize) -> u32 {
        match physical_row(chronological_row) {
            0 => self.first,
            row => self.extra + (row as u32 - 1) * self.rows,
        }
    }
}

fn q5_extra_logits(stride: u32, rows: u32, tail: u32) -> Option<u32> {
    let extra = stride.checked_mul(WIDTH as u32)?;
    let end = extra.checked_add(rows.checked_mul(WIDTH as u32 - 1)?)?;
    (end <= tail).then_some(extra)
}

fn physical_row(chronological_row: usize) -> usize {
    WIDTH - 1 - chronological_row
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VerifyHead {
    Greedy,
    GreedyBatch(HeadLogits),
    Sampled,
    SampledBatch(HeadLogits),
}

impl VerifyHead {
    fn new(sampled: bool, q5_logits: Option<HeadLogits>) -> Self {
        match (sampled, q5_logits) {
            (false, None) => Self::Greedy,
            (false, Some(logits)) => Self::GreedyBatch(logits),
            (true, None) => Self::Sampled,
            (true, Some(logits)) => Self::SampledBatch(logits),
        }
    }

    fn sampled(self) -> bool {
        matches!(self, Self::Sampled | Self::SampledBatch(_))
    }

    fn label(self) -> &'static str {
        match self {
            Self::Greedy => "scalar",
            Self::GreedyBatch(_) => "batched-q5",
            Self::Sampled => "sampled-lazy",
            Self::SampledBatch(_) => "sampled-batched-q5",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::gpu) struct VerifyKey {
    journal: [u32; 3],
    tapped: bool,
    head: VerifyHead,
    stock_loop: bool,
}

impl Step<'_> {
    fn verify_head_scratch(&self) -> Option<HeadLogits> {
        if self.model.output.ty != crate::gguf::T_Q5_K {
            return None;
        }
        HeadLogits::new(self.ar, self.model.output.rows)
    }

    // Tapped verification has already mixed the same normalized head inputs.
    fn verify_project_logits(&mut self, logits: HeadLogits, states: &[usize]) -> Result<()> {
        if self.draft_rows == 0 {
            self.mix_head(0..WIDTH, states)?;
        }
        let ar = self.ar;
        let head = &self.model.output;
        self.go_in(
            KernelId::VerifyQ5Head,
            &HeadArgs {
                weight: words(head.off),
                row_bytes: head.row_bytes,
                rows: logits.rows,
                k: head.k,
                input: ar.fout,
                stride: ar.stride,
                logits: logits.first,
                extra_logits: logits.extra,
                width: WIDTH as u32,
            },
            ((logits.rows as usize).div_ceil(8), 1, 1),
            128,
            0..ar.allocation_words(),
            4 * 256 * 4,
        )
    }

    pub(super) fn verify_output(
        &mut self,
        live: LiveInputs,
        positions: Range<usize>,
        states: &[usize],
    ) -> Result<()> {
        debug_assert_eq!(positions, 0..WIDTH);
        match live.head {
            VerifyHead::Sampled => Ok(()),
            VerifyHead::SampledBatch(logits) => self.verify_project_logits(logits, states),
            VerifyHead::GreedyBatch(logits) => {
                self.verify_project_logits(logits, states)?;
                for pos in positions {
                    self.write_argmax(pos, logits.at(pos))?;
                }
                Ok(())
            }
            VerifyHead::Greedy => {
                for pos in positions {
                    self.project_head(physical_row(pos), states)?;
                    self.write_argmax(pos, self.ar.logits)?;
                }
                Ok(())
            }
        }
    }

    // Caller has already reserved the physical KV/tape range and saved the transaction.
    fn verify_graph(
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
                head: key.head,
                stock_loop: key.stock_loop,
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
            let started = Instant::now();
            let captured = GraphBuilder::capture(&stream, || {
                self.prefill_body(0, WIDTH, false, None, None, &[])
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
                        "[inkling] whole W4 HIP graph: taps={} sampled={} nodes={nodes} build_ms={:.3} head={}",
                        key.tapped, key.head.sampled(), started.elapsed().as_secs_f64() * 1000., key.head.label()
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
        if key.head.sampled() {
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

pub(in crate::gpu) struct Checked {
    pub receipt: [u32; DETECTOR],
    pub safe_rows: usize,
    #[cfg(test)]
    pub active: bool,
    head: VerifyHead,
}

impl Checked {
    pub(in crate::gpu) fn crossing_offer(&self, keep: usize, next: Option<u32>) -> Option<u32> {
        let offered = self.receipt[7] as usize;
        if keep == self.safe_rows && (1..offered).contains(&keep) {
            next.filter(|&id| id == self.receipt[keep - 1])
        } else {
            None
        }
    }

    pub(in crate::gpu) fn predict(&self, e: &mut Engine, row: usize, sampler: &mut Sampler) -> Result<u32> {
        assert!(row < self.safe_rows);
        match self.head {
            VerifyHead::Greedy | VerifyHead::GreedyBatch(_) => Ok(self.receipt[8 + row]),
            VerifyHead::SampledBatch(logits) => e.sample_at(sampler, logits.at(row)),
            VerifyHead::Sampled => {
                // The tapped trunk left the normalized inputs in their reverse
                // chronological rows. Project only the row the walk reached.
                let ar = e.arena;
                let row = physical_row(row);
                let mut step = Step::new(&e.model, &mut e.device, &e.cache, ar, e.prefill);
                step.weight = super::OUTPUT_SET;
                step.device.bind(step.model, step.weight)?;
                step.project_mixed_head(ar.rows(row..row + 1).start as u32 + ar.fout)?;
                e.sample(sampler)
            }
        }
    }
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
        Ok(Self { undo: Undo::new(&e.device.stream, cache, e.device.sequence_cs_bytes() / size_of::<f32>())? })
    }

    #[cfg(feature = "serve")]
    pub(in crate::gpu) fn sequence_bytes(e: &Engine) -> usize {
        let [swa, full] = e.cache.prefix_planes(0, 0);
        let cs = e.device.sequence_cs_bytes();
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
    ) -> Result<Checked> {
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

    pub(in crate::gpu) fn commit_selected(&mut self, e: &mut Engine, pos: usize, keep: usize, correction: Option<u32>) -> Result<()> {
        self.commit(e, pos, keep)?;
        if keep != 0 && e.device.implants.has_stock_loop_escape() {
            e.device.publish_verify_loop(keep)?;
        }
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
    ) -> Result<Checked> {
        let stream = e.device.stream.clone();
        let (ptr, _write) = self.undo.row0.as_mut().unwrap().device_ptr_mut(&stream);
        let [lo, hi] = pointer_words(ptr as u64);
        let arena = e.device.prefill_geometry(e.arena, e.prefill_width).0;
        let tapped = e.device.draft_capacity().is_some();
        let stock_loop = e.device.implants.has_stock_loop_escape();
        let mut step = Step::new(&e.model, &mut e.device, &e.cache, arena, e.prefill);
        if tapped {
            step.enable_draft_taps(WIDTH);
        }
        assert!(!sampled || tapped);
        let head = VerifyHead::new(sampled, step.verify_head_scratch());
        step.verify_graph(pos, rows, root, eos, VerifyKey { journal: [lo, hi, 0], tapped, head, stock_loop })?;
        let receipt = &e.device.whole_decode.verify.as_ref().unwrap().receipt;
        let words = if stock_loop { DETECTOR + 1 } else if sampled { 8 } else { DETECTOR };
        let result = stream.clone_dtoh(&receipt.slice(..words))?;
        e.device.check_experts()?;
        let mut checks = [0; DETECTOR];
        let predicted_words = DETECTOR.min(words);
        checks[..predicted_words].copy_from_slice(&result[..predicted_words]);
        let gate = if stock_loop { result[DETECTOR] } else { WIDTH as u32 };
        let active = gate == u32::MAX;
        let safe_rows = if active { 0 } else { gate as usize };
        assert!(safe_rows <= WIDTH);
        Ok(Checked {
            receipt: checks,
            head,
            safe_rows,
            #[cfg(test)]
            active,
        })
    }
}

fn guards(e: &Engine, pos: usize) -> Result<()> {
    if !e.device.can_capture_whole_decode() || !e.prefill.is_fast() {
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
    let logits = HeadLogits { first: end, extra, rows };
    assert_eq!(
        std::array::from_fn::<_, WIDTH, _>(|row| logits.at(row)),
        [extra + 2 * rows, extra + rows, extra, end],
    );
    assert!(matches!(VerifyHead::new(true, None), VerifyHead::Sampled));
    assert!(matches!(VerifyHead::new(false, None), VerifyHead::Greedy));
}

#[cfg(test)]
#[test]
#[ignore = "requires a gfx1201 GPU and INK_TEST_IQ3_MODEL"]
fn sampled_w4_head_matches_scalar_bits_and_continuation() -> Result<()> {
    use crate::cli::cli_runtime::InferenceSession;
    use crate::gpu::{fresh_session, reload, Guidance, Profile, SessionKind, Tokenizer};

    let mut e = Engine::load_with_prefill(
        &std::env::var("INK_TEST_IQ3_MODEL")?,
        4096,
        0,
        SessionKind::Messages,
        Guidance::Hidden,
        Profile::Fast,
        reload::Placement::Untracked,
    )?;
    e.device.whole_decode.enabled = true;
    let mut verify = Verify::new(&mut e)?;
    e.device.attach_draft_taps(64, 0, Box::new(|_, _, _, _| Ok(())))?;
    let eos = Tokenizer::load(&e.model.g).eos;
    let mut session = fresh_session(&mut e, eos);
    session.prefill(&[100, 101, 102, 103, 104, 105, 106, 107], true)?;
    let pos = session.pos;
    let e = session.engine;
    let stream = e.device.stream.clone();
    let proposals = stream.clone_htod(&[108, eos as i32, 110, 111, 112, 113, 114])?;
    let (ptr, _read) = proposals.device_ptr(&stream);
    let rows = NonNull::new(ptr.cast::<i32>()).unwrap();
    let selected = verify.check(e, pos, 99, eos, rows, true)?;
    assert_eq!(selected.receipt[7], 2);
    let VerifyHead::SampledBatch(logits) = selected.head else {
        panic!("stock native IQ3 should qualify for the W4 head");
    };
    for row in (0..WIDTH).rev() {
        let mut src = e.arena;
        src.logits = logits.at(row);
        let batch = e.device.read_logits(src, e.model.n_vocab)?;
        let ar = e.arena;
        let physical = physical_row(row);
        let mut step = Step::new(&e.model, &mut e.device, &e.cache, ar, e.prefill);
        step.weight = super::OUTPUT_SET;
        step.device.bind(step.model, step.weight)?;
        step.project_mixed_head(ar.rows(physical..physical + 1).start as u32 + ar.fout)?;
        let scalar = e.logits()?;
        assert!(batch.iter().zip(&scalar).all(|(a, b)| a.to_bits() == b.to_bits()),
                "W4 projection changed f32 logits at row {row}");
    }

    // Replaying refreshes row zero, whose normal tail the scalar reads borrowed.
    verify.commit(e, pos, 0)?;
    let selected = verify.check(e, pos, 99, eos, rows, true)?;
    let mut batch = Sampler::new(0.81, 64, 0.9, e.model.softcap, 71);
    let mut scalar = Sampler::new(0.81, 64, 0.9, e.model.softcap, 71);
    let expected = selected.predict(e, 0, &mut batch)?;
    verify.commit_selected(e, pos, 1, Some(expected))?;
    let state = e.device.capture_prefix_state(&e.cache, pos + 1)?;
    let graphs = e.device.whole_decode.verify.as_ref().unwrap();
    assert_eq!((graphs.builds, graphs.replays), (1, 2));

    verify.commit(e, pos, 0)?;
    e.device.release_verify()?;
    drop(verify);
    let mut verify = Verify::new(e)?;
    let mut lazy = verify.check(e, pos, 99, eos, rows, true)?;
    lazy.head = VerifyHead::Sampled;
    let actual = lazy.predict(e, 0, &mut scalar)?;
    assert_eq!(actual, expected);
    let resume = |rng| {
        let mut sampler = Sampler::new(1.0, 8, 1.0, 0.0, 0);
        sampler.set_rng(rng);
        std::array::from_fn::<_, 32, _>(|_| sampler.sample(&[1.0; 8]))
    };
    assert_eq!(resume(batch.rng()), resume(scalar.rng()));
    verify.commit_selected(e, pos, 1, Some(actual))?;
    let continuation = e.device.capture_prefix_state(&e.cache, pos + 1)?;
    assert!(state.exact_words(&continuation));
    let graphs = e.device.whole_decode.verify.as_ref().unwrap();
    assert_eq!((graphs.builds, graphs.replays), (1, 1));
    e.device.release_verify()?;
    e.device.remove_draft_taps()?;
    Ok(())
}

#[cfg(test)]
mod stock_cut_tests {
    use super::*;

    #[test]
    fn only_the_reached_crossing_offer_requires_scalar() {
        for safe_rows in 1..WIDTH {
            let mut receipt = [0; DETECTOR];
            receipt[..3].copy_from_slice(&[11, 12, 13]);
            receipt[7] = WIDTH as u32;
            let mut checked = Checked { head: VerifyHead::Greedy, receipt, safe_rows, active: false };
            let cut = Some(checked.receipt[safe_rows - 1]);
            assert_eq!(checked.crossing_offer(safe_rows, cut), cut);
            assert_eq!(checked.crossing_offer(safe_rows - 1, cut), None);
            assert_eq!(checked.crossing_offer(safe_rows, Some(14)), None);
            assert_eq!(checked.crossing_offer(safe_rows, None), None);
            checked.receipt[7] = safe_rows as u32;
            assert_eq!(checked.crossing_offer(safe_rows, cut), None);
        }
    }
}
