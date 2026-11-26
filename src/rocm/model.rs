//! CPU weight binding for the ROCm engine: opens the exact Inkling-2-Mini Q4_K_M GGUF, validates
//! its metadata and tensors, packs the small F32/BF16 parameter tables, and plans one packed weight
//! set per physical layer (plus the embedding and the output alone) for streaming to the device.
//! Ported from engine.rs; the one change is that every `QW::off` is relative to its own weight set
//! instead of the file, so a single set can be bound at a time without copying the whole model.

use crate::gguf::{type_name, Gguf, Tensor, Value, T_F32, T_Q4_K, T_Q5_0, T_Q6_K, T_Q8_0};

pub(super) const E: usize = 2304;
pub(super) const NH: usize = 24;
pub(super) const NKV: usize = 8;
pub(super) const HD: usize = 128;
pub(super) const NREL: usize = 16;
pub(super) const EXT: usize = 1024;
pub(super) const NEXP: usize = 128;
pub(super) const TOPK: usize = 8;
pub(super) const FF: usize = 1152;
pub(super) const NCH: usize = 2 * NKV * HD + 2 * E;
pub(super) use crate::traversal::{BLOCK, LOOP_END, LOOP_START, N_PASS, N_PHYS, N_SLOT};
/// weight sets beyond the physical layers: `weights[EMBED_SET]` holds the embedding, `weights[OUTPUT_SET]` the lm head
pub(super) const EMBED_SET: usize = N_PHYS;
pub(super) const OUTPUT_SET: usize = N_PHYS + 1;

const ARCH: &str = "inkling2_loop";
/// rank of the loop control gates (loop.gate_rank)
const LOOP_RANK: usize = 64;
/// attn_res_query may drive at most the three attention input mixes
const N_ATTN_Q_MAX: usize = 3;

type Er = Box<dyn std::error::Error>;

fn fail(msg: String) -> Er { msg.into() }

// ----------------------------------------------------------------------------- weights

/// one quantized matrix (or expert stack); `off` is relative to the owning weight set
#[derive(Clone, Copy, Default, Debug)]
pub(super) struct QW { pub(super) off: u64, pub(super) row_bytes: u32, pub(super) ty: u32, pub(super) rows: u32, pub(super) k: u32, pub(super) expert_bytes: u64 }

pub(super) struct Layer {
    pub(super) swa: bool,
    pub(super) wq: QW, pub(super) wgate: QW, pub(super) wk: QW, pub(super) wv: QW, pub(super) wo: QW, pub(super) wrel: QW, pub(super) wsink: QW,
    pub(super) kconvp: Option<QW>, pub(super) vconvp: Option<QW>,
    pub(super) attn_norm: i32, pub(super) q_inp_norm: i32, pub(super) k_inp_norm: i32, pub(super) v_inp_norm: i32,
    pub(super) attn_res_query: i32, pub(super) n_attn_q: u32,
    pub(super) ffn_res_query: u32, pub(super) ffn_norm: u32,
    pub(super) q_clip: u32, pub(super) rel_clip: u32, pub(super) rel_bias: u32, pub(super) k_conv: u32, pub(super) v_conv: u32,
    pub(super) attn_post_conv: u32, pub(super) ffn_post_conv: u32,
    pub(super) router: u32, pub(super) exp_bias: u32,
    pub(super) gu: QW, pub(super) dn: QW,
}

pub(super) struct LoopW { pub(super) msg_query: u32, pub(super) down: [u32; 4], pub(super) gain: [u32; 4], pub(super) forget: [u32; 4] }

/// the packed ranges of one weight set: the tensors of one layer (or the embedding / output alone),
/// laid out once at load in a fixed order, each 16-byte aligned. `pack` materializes a set from the
/// mapped GGUF into a caller buffer, one set at a time; the model is never copied as a whole.
pub(super) struct WeightSet {
    /// (offset in the packed set, byte offset in the mapped file, length), ascending
    parts: Vec<(u64, u64, u64)>,
    size: usize,
}

impl WeightSet {
    pub(super) fn size(&self) -> usize { self.size }

    /// copies the set into `dst`, which must be exactly `size()` bytes, a prefix of it (a clipped
    /// final tensor; for chunked staging), or longer (the set fills the prefix). Tensor bytes are
    /// the GGUF bytes verbatim; alignment gaps are never written.
    pub(super) fn pack(&self, g: &Gguf, dst: &mut [u8]) {
        let fill = self.size.min(dst.len());
        self.pack_range(g, 0, &mut dst[..fill]);
    }

    pub(super) fn packed_span<'a>(&self, g: &'a Gguf, offset: usize, length: usize) -> &'a [u8] {
        let offset = offset as u64;
        let end = offset + length as u64;
        let &(at, file_off, _) = self.parts.iter()
            .find(|&&(at, _, size)| at <= offset && end <= at + size)
            .expect("expert range must lie within its tensor");
        let source = (file_off + offset - at) as usize;
        // The loader checked this tensor's entire span against the mapping.
        unsafe { std::slice::from_raw_parts(g.map.add(source), length) }
    }

    pub(super) fn pack_range(&self, g: &Gguf, offset: usize, dst: &mut [u8]) {
        let limit = offset + dst.len();
        assert!(limit <= self.size);
        for &(at, file_off, len) in &self.parts {
            let start = offset.max(at as usize);
            let end = limit.min((at + len) as usize);
            if start < end {
                // The loader checked this tensor's entire span against the mapping.
                let source = file_off as usize + start - at as usize;
                let src = unsafe { std::slice::from_raw_parts(g.map.add(source), end - start) };
                dst[start - offset..end - offset].copy_from_slice(src);
            }
        }
    }
}

/// assigns each tensor of one set its place, in the order `place` is called
struct SetPlanner { off: u64, parts: Vec<(u64, u64, u64)> }
impl SetPlanner {
    fn place(&mut self, t: &Tensor) -> QW {
        self.off = (self.off + 15) & !15;
        let at = self.off;
        self.parts.push((at, t.file_off, t.nbytes));
        self.off = at + t.nbytes;
        let rb = t.row_bytes();
        QW { off: at, row_bytes: rb as u32, ty: t.ty, rows: t.ne[1] as u32, k: t.ne[0] as u32, expert_bytes: rb * t.ne[1] }
    }
    fn finish(self) -> WeightSet { WeightSet { parts: self.parts, size: (self.off as usize + 15) & !15 } }
}

struct Pb { data: Vec<u8> }
impl Pb {
    /// every table starts 256-byte aligned; the kernels' vector loads into PB rely on it
    fn align(&mut self) { while !self.data.len().is_multiple_of(256) { self.data.push(0); } }
    fn f32(&mut self, g: &Gguf, name: &str, ne: &[u64]) -> Result<u32, Er> {
        self.align();
        let off = self.data.len() as u32;
        let t = tensor(g, name)?;
        check(t, name, &[T_F32], ne)?;
        self.data.extend_from_slice(g.bytes(t));
        Ok(off)
    }
    /// F32 -> BF16 (round to nearest even). Lossless for this model's bf16-origin matrices.
    fn bf16(&mut self, g: &Gguf, name: &str, ne: &[u64]) -> Result<u32, Er> {
        self.align();
        let off = self.data.len() as u32;
        let t = tensor(g, name)?;
        check(t, name, &[T_F32], ne)?;
        for c in g.bytes(t).as_chunks::<4>().0 {
            let u = u32::from_le_bytes(*c);
            let r = u.wrapping_add(0x7FFF + ((u >> 16) & 1)) >> 16;
            self.data.extend_from_slice(&(r as u16).to_le_bytes());
        }
        Ok(off)
    }
    /// like `f32`, but the table's presence must match `expect` (the swa pattern decides which layers carry it)
    fn opt_f32(&mut self, g: &Gguf, name: &str, ne: &[u64], expect: bool) -> Result<i32, Er> {
        if g.opt(name).is_some() != expect {
            return Err(fail(format!("{name}: presence disagrees with attention.sliding_window_pattern")));
        }
        Ok(if expect { self.f32(g, name, ne)? as i32 } else { -1 })
    }
}

// ----------------------------------------------------------------------------- model

pub(super) struct Model {
    pub(super) g: Gguf,
    pub(super) layers: Vec<Layer>,
    pub(super) loops: Vec<LoopW>,
    pub(super) tok_embd: QW,
    pub(super) tok_norm: u32,
    pub(super) output: QW,
    pub(super) output_norm: u32,
    pub(super) output_res_query: u32,
    /// unpadded vocabulary; `tok_embd.rows` / `output.rows` carry the padded count
    pub(super) n_vocab: usize,
    pub(super) eps: f32,
    pub(super) log_alpha: f32,
    pub(super) log_floor: f32,
    pub(super) situ_beta: f32,
    pub(super) situ_lbeta: f32,
    pub(super) wscale: f32,
    pub(super) softcap: f32,
    pub(super) pb: Vec<u8>,
    /// one set per physical layer, then the embedding and the output alone
    pub(super) weights: Vec<WeightSet>,
}

impl Model {
    pub(super) fn load(path: &str) -> Result<Model, Er> {
        let g = Gguf::open(path)?;
        let arch = match g.kv.get("general.architecture") { Some(Value::S(s)) => s.clone(), v => return Err(fail(format!("general.architecture: expected a string, found {v:?}"))) };
        if arch != ARCH { return Err(fail(format!("unsupported architecture {arch}"))); }
        let a = |k: &str| format!("{ARCH}.{k}");
        let kv = |k: &str, want: usize| -> Result<(), Er> {
            let v = ku(&g, k)?;
            if v as usize != want { return Err(fail(format!("{k}: expected {want}, found {v}"))); }
            Ok(())
        };
        kv(&a("embedding_length"), E)?;
        kv(&a("block_count"), N_PHYS)?;
        kv(&a("expert_count"), NEXP)?;
        kv(&a("expert_used_count"), TOPK)?;
        kv(&a("loop.start"), LOOP_START)?;
        kv(&a("loop.end"), LOOP_END)?;
        kv(&a("loop.count"), N_PASS)?;
        kv(&a("attn_res.block_size"), BLOCK)?;
        kv(&a("attention.sliding_window"), EXT)?;
        kv(&a("attention.relative_extent"), EXT)?;
        kv(&a("attention.relative_length"), NREL)?;
        kv(&a("attention.key_length"), HD)?;
        kv(&a("attention.value_length"), HD)?;
        kv(&a("attention.key_length_swa"), HD)?;
        kv(&a("attention.value_length_swa"), HD)?;
        kv(&a("feed_forward_length"), FF)?;
        kv(&a("expert_feed_forward_length"), FF)?;
        let ints = |k: &str, want: usize| -> Result<(), Er> {
            match g.kv.get(k) {
                Some(Value::AI(v)) if v.len() == N_PHYS => {
                    if v.iter().all(|&x| x as usize == want) { Ok(()) } else { Err(fail(format!("{k}: expected {N_PHYS} entries of {want}, found {v:?}"))) }
                }
                v => Err(fail(format!("{k}: expected an integer list, found {v:?}"))),
            }
        };
        ints(&a("attention.head_count"), NH)?;
        ints(&a("attention.head_count_kv"), NKV)?;
        let swa_pat = match g.kv.get(&a("attention.sliding_window_pattern")) {
            Some(Value::AB(v)) if v.len() == N_PHYS => v.clone(),
            v => return Err(fail(format!("{}: expected {N_PHYS} booleans, found {:?}", a("attention.sliding_window_pattern"), v))),
        };
        let n_vocab = ku(&g, &a("vocab_size_unpadded"))? as usize;
        let vocab_pad = ku(&g, &a("vocab_size"))? as usize;
        if n_vocab > vocab_pad { return Err(fail(format!("vocab_size_unpadded {n_vocab} exceeds vocab_size {vocab_pad}"))); }

        let mut pb = Pb { data: Vec::new() };
        let mut layers = Vec::new();
        let mut weights = Vec::new();
        for (i, &swa) in swa_pat.iter().enumerate() {
            let n = |s: &str| format!("blk.{i}.{s}");
            let attn_norm = pb.opt_f32(&g, &n("attn_norm.weight"), &[E as u64], swa)?;
            let q_inp_norm = pb.opt_f32(&g, &n("attn_q_inp_norm.weight"), &[E as u64], !swa)?;
            let k_inp_norm = pb.opt_f32(&g, &n("attn_k_inp_norm.weight"), &[E as u64], !swa)?;
            let v_inp_norm = pb.opt_f32(&g, &n("attn_v_inp_norm.weight"), &[E as u64], !swa)?;
            let arq = n("attn_res_query.weight");
            let (attn_res_query, n_attn_q) = match g.opt(&arq) {
                Some(t) => {
                    let rows = t.ne.get(1).copied().unwrap_or(1);
                    if t.ty != T_F32 || t.ne.first() != Some(&(E as u64)) || t.ne.len() > 2 || rows == 0 || rows as usize > N_ATTN_Q_MAX {
                        return Err(fail(format!("{arq}: expected F32 [{E}] or [{E}, 1..={N_ATTN_Q_MAX}], found {} {:?}", type_name(t.ty), t.ne)));
                    }
                    (pb.f32(&g, &arq, &t.ne)? as i32, rows as u32)
                }
                None => (-1, 0),
            };
            let mut set = SetPlanner { off: 0, parts: Vec::new() };
            let wq = qw(&mut set, &g, &n("attn_q.weight"), &[T_Q4_K], &[E as u64, (NH * HD) as u64])?;
            let wgate = qw(&mut set, &g, &n("attn_gate.weight"), &[T_Q4_K], &[E as u64, (NH * HD) as u64])?;
            let wk = qw(&mut set, &g, &n("attn_k.weight"), &[T_Q4_K], &[E as u64, (NKV * HD) as u64])?;
            let wv = qw(&mut set, &g, &n("attn_v.weight"), &[T_Q4_K, T_Q6_K], &[E as u64, (NKV * HD) as u64])?;
            let wo = qw(&mut set, &g, &n("attn_output.weight"), &[T_Q4_K], &[(NH * HD) as u64, E as u64])?;
            let wrel = qw(&mut set, &g, &n("attn_rel.weight"), &[T_Q4_K], &[E as u64, (NH * NREL) as u64])?;
            let wsink = qw(&mut set, &g, &n("attn_sink_proj.weight"), &[T_Q4_K], &[E as u64, NH as u64])?;
            // 32 = the 4 conv taps of each of the NKV kv groups; only the non-swa layers carry these
            let kconvp = match (g.opt(&n("attn_k_conv_proj.weight")), !swa) {
                (Some(_), true) => Some(qw(&mut set, &g, &n("attn_k_conv_proj.weight"), &[T_Q4_K], &[E as u64, (4 * NKV) as u64])?),
                (None, false) => None,
                _ => return Err(fail(format!("{}: presence disagrees with attention.sliding_window_pattern", n("attn_k_conv_proj.weight")))),
            };
            let vconvp = match (g.opt(&n("attn_v_conv_proj.weight")), !swa) {
                (Some(_), true) => Some(qw(&mut set, &g, &n("attn_v_conv_proj.weight"), &[T_Q4_K], &[E as u64, (4 * NKV) as u64])?),
                (None, false) => None,
                _ => return Err(fail(format!("{}: presence disagrees with attention.sliding_window_pattern", n("attn_v_conv_proj.weight")))),
            };
            let gu = qw(&mut set, &g, &n("ffn_gate_up_exps.weight"), &[T_Q4_K], &[E as u64, (2 * FF) as u64, NEXP as u64])?;
            let dn = qw(&mut set, &g, &n("ffn_down_exps.weight"), &[T_Q8_0, T_Q5_0], &[FF as u64, E as u64, NEXP as u64])?;
            let layer = Layer {
                swa,
                wq, wgate, wk, wv, wo, wrel, wsink, kconvp, vconvp,
                attn_norm, q_inp_norm, k_inp_norm, v_inp_norm, attn_res_query, n_attn_q,
                ffn_res_query: pb.f32(&g, &n("ffn_res_query.weight"), &[E as u64])?,
                ffn_norm: pb.f32(&g, &n("ffn_norm.weight"), &[E as u64])?,
                q_clip: pb.f32(&g, &n("attn_q_clip.weight"), &[HD as u64, NH as u64])?,
                rel_clip: pb.f32(&g, &n("attn_rel_clip.weight"), &[NREL as u64, NH as u64])?,
                rel_bias: pb.f32(&g, &n("attn_rel_bias.weight"), &[NREL as u64, EXT as u64])?,
                k_conv: pb.f32(&g, &n("attn_k_conv.weight"), &[4, (NKV * HD) as u64])?,
                v_conv: pb.f32(&g, &n("attn_v_conv.weight"), &[4, (NKV * HD) as u64])?,
                attn_post_conv: pb.f32(&g, &n("attn_post_conv.weight"), &[4, E as u64])?,
                ffn_post_conv: pb.f32(&g, &n("ffn_post_conv.weight"), &[4, E as u64])?,
                router: pb.bf16(&g, &n("ffn_gate_inp.weight"), &[E as u64, NEXP as u64])?,
                exp_bias: pb.f32(&g, &n("exp_probs_b.bias"), &[NEXP as u64])?,
                gu, dn,
            };
            layers.push(layer);
            weights.push(set.finish());
        }
        let mut loops = Vec::new();
        for i in LOOP_START..LOOP_END {
            let n = |s: &str| format!("blk.{i}.{s}");
            let names = ["q", "k", "v", "ffn"];
            let mut lw = LoopW { msg_query: pb.f32(&g, &n("loop_msg_query.weight"), &[E as u64, 4])?, down: [0; 4], gain: [0; 4], forget: [0; 4] };
            for (c, name) in names.iter().enumerate() {
                lw.down[c] = pb.bf16(&g, &n(&format!("loop_{name}_ctrl_down.weight")), &[(2 * E) as u64, LOOP_RANK as u64])?;
                lw.gain[c] = pb.bf16(&g, &n(&format!("loop_{name}_ctrl_gain.weight")), &[LOOP_RANK as u64, E as u64])?;
                lw.forget[c] = pb.bf16(&g, &n(&format!("loop_{name}_ctrl_forget.weight")), &[LOOP_RANK as u64, E as u64])?;
            }
            loops.push(lw);
        }
        let tok_norm = pb.f32(&g, "token_embd_norm.weight", &[E as u64])?;
        let output_norm = pb.f32(&g, "output_norm.weight", &[E as u64])?;
        let output_res_query = pb.f32(&g, "output_res_query.weight", &[E as u64])?;
        let mut embed = SetPlanner { off: 0, parts: Vec::new() };
        let tok_embd = qw(&mut embed, &g, "token_embd.weight", &[T_Q4_K], &[E as u64, vocab_pad as u64])?;
        weights.push(embed.finish());
        let mut head = SetPlanner { off: 0, parts: Vec::new() };
        let output = qw(&mut head, &g, "output.weight", &[T_Q6_K], &[E as u64, vocab_pad as u64])?;
        weights.push(head.finish());

        let eps = kf(&g, &a("attention.layer_norm_rms_epsilon"))? as f32;
        let log_alpha = kf(&g, &a("attention.log_scale_alpha"))? as f32;
        let log_floor = kf(&g, &a("attention.log_scale_floor"))? as f32;
        let situ_beta = kf(&g, &a("activation.situ_beta"))? as f32;
        let situ_lbeta = kf(&g, &a("activation.situ_linear_beta"))? as f32;
        let wscale = kf(&g, &a("expert_weights_scale"))? as f32;
        let softcap = kf(&g, &a("final_logit_softcapping"))? as f32;
        let pb = pb.data;
        Ok(Model { g, layers, loops, tok_embd, tok_norm, output, output_norm, output_res_query, n_vocab, eps, log_alpha, log_floor,
                   situ_beta, situ_lbeta, wscale, softcap, pb, weights })
    }
}

/// validates one tensor and places it in `set`
fn qw(set: &mut SetPlanner, g: &Gguf, name: &str, tys: &[u32], ne: &[u64]) -> Result<QW, Er> {
    let t = tensor(g, name)?;
    check(t, name, tys, ne)?;
    Ok(set.place(t))
}

fn tensor<'a>(g: &'a Gguf, name: &str) -> Result<&'a Tensor, Er> {
    g.tensors.get(name).ok_or_else(|| fail(format!("missing tensor {name}")))
}

/// exact type and shape: every QW/PB offset the engine hands a kernel is only as safe as the
/// shape it was validated against here
fn check(t: &Tensor, name: &str, tys: &[u32], ne: &[u64]) -> Result<(), Er> {
    if !tys.contains(&t.ty) {
        let want = tys.iter().map(|&t| type_name(t)).collect::<Vec<_>>().join("|");
        return Err(fail(format!("{name}: expected {want} data, found {}", type_name(t.ty))));
    }
    if t.ne != ne { return Err(fail(format!("{name}: expected shape {ne:?}, found {:?}", t.ne))); }
    Ok(())
}

fn ku(g: &Gguf, key: &str) -> Result<u64, Er> {
    match g.kv.get(key) {
        Some(Value::U(u)) => Ok(*u),
        Some(Value::I(i)) => Ok(*i as u64),
        Some(v) => Err(fail(format!("{key}: expected an integer, found {v:?}"))),
        None => Err(fail(format!("missing metadata {key}"))),
    }
}

fn kf(g: &Gguf, key: &str) -> Result<f64, Er> {
    match g.kv.get(key) {
        Some(Value::F(f)) => Ok(*f),
        Some(Value::U(_) | Value::I(_) | Value::B(_)) => ku(g, key).map(|u| u as f64),
        Some(v) => Err(fail(format!("{key}: expected a number, found {v:?}"))),
        None => Err(fail(format!("missing metadata {key}"))),
    }
}
