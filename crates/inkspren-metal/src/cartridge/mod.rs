use crate::engine::Engine;
use crate::cache::kv256k::{Kv256kPool, Kv256kSession};
use crate::session::{Renderer, Session};
use inkspren_core::ikv::*;
use inkspren_core::sampler::Sampler;
use inkspren_core::tokenizer::Tokenizer;
use objc2_metal::{MTLBuffer, MTLCommandBuffer};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

pub mod harness;
pub mod task_bench;

pub trait MountedIkvMetalExt {
    fn validate_for_engine(&self, eng: &Engine) -> Result<(), String>;
    fn mount_full_slice_into_engine(&self, eng: &Engine, dst_pos0: usize, t_start: usize, t_end: usize) -> Result<u64, String>;
    fn mount_full_into_engine(&self, eng: &Engine, dst_pos0: usize, skip_first: usize) -> Result<u64, String>;
    fn mount_swa_slice_into_engine(&self, eng: &Engine, dst_pos0: usize, slice_t0: usize, loc_start: usize, loc_end: usize) -> Result<u64, String>;
    fn mount_swa_range_into_engine(&self, eng: &Engine, file_g_start: usize, loc_start: usize, loc_end: usize) -> Result<u64, String>;
    fn mount_cs_into_engine(&self, eng: &Engine) -> Result<u64, String>;
}

impl MountedIkvMetalExt for MountedIkv {
    fn validate_for_engine(&self, eng: &Engine) -> Result<(), String> {
        if self.header.model_vocab as usize != eng.n_vocab {
            return Err(format!(
                "{}: vocab mismatch (cartridge {} vs engine {})",
                self.path, self.header.model_vocab, eng.n_vocab
            ));
        }
        let n_swa = eng.slot_kind.iter().filter(|k| k.0).count();
        let n_full = N_SLOT - n_swa;
        if n_full != IKV_N_FULL || n_swa != IKV_N_SWA {
            return Err(format!(
                "{}: engine slot layout ({n_full} full, {n_swa} swa) does not match IKV1",
                self.path
            ));
        }
        Ok(())
    }
    fn mount_full_slice_into_engine(
        &self,
        eng: &Engine,
        dst_pos0: usize,
        t_start: usize,
        t_end: usize,
    ) -> Result<(usize, u64), String> {
        if t_start >= t_end {
            return Ok((0, 0));
        }
        let full_slots: Vec<usize> = (0..N_SLOT).filter(|&s| !eng.slot_kind[s].0).collect();
        let cap = eng.full_cap.get();
        let kv_buf = eng.kv_full.borrow();
        let dst_addr = kv_buf.contents().as_ptr() as usize;
        let mut k_heads = Vec::with_capacity(IKV_N_FULL * NKV);
        let mut v_heads = Vec::with_capacity(IKV_N_FULL * NKV);
        for &s in &full_slots {
            let (kb, vb, _) = eng.kv_slot(s);
            let kb = kb as usize;
            let vb = vb as usize;
            for g in 0..NKV {
                let k_ptr = unsafe { (dst_addr as *mut u16).add(kb + g * cap * HD) } as usize;
                let v_ptr = unsafe { (dst_addr as *mut u16).add(vb + g * cap * HD) } as usize;
                k_heads.push(k_ptr);
                v_heads.push(v_ptr);
            }
        }
        let res = self.decode_full_range_to_heads(t_start, t_end, dst_pos0, &k_heads, &v_heads);
        drop(kv_buf);
        res
    }
    fn mount_full_into_engine(
        &self,
        eng: &Engine,
        dst_pos0: usize,
        skip_first: usize,
    ) -> Result<u64, String> {
        let n_toks = self.n_tokens();
        if skip_first >= n_toks {
            return Ok(0);
        }
        self.mount_full_slice_into_engine(eng, dst_pos0 + skip_first, skip_first, n_toks)
            .map(|(_, bytes)| bytes)
    }
    fn mount_swa_slice_into_engine(
        &self,
        eng: &Engine,
        dst_pos0: usize,
        slice_t_start: usize,
        loc_start: usize,
        loc_end: usize,
    ) -> Result<u64, String> {
        let n_toks = self.n_tokens();
        let swa_len = self.swa_tail_len();
        if swa_len == 0 || loc_start >= loc_end {
            return Ok(0);
        }
        let tail_base = n_toks.saturating_sub(swa_len);
        let eff_start = loc_start.max(tail_base).max(slice_t_start);
        let eff_end = loc_end.min(n_toks);
        if eff_start >= eff_end {
            return Ok(0);
        }
        let t_start = eff_start - tail_base;
        let t_end = eff_end - tail_base;

        let kv_fmt = self.header.kv_format;
        let tiered = (self.header.flags & IKV_FLAG_SWA_TIERED) != 0;
        let swa_total_bytes = self.header.swa_tail_len_bytes as usize;
        if swa_total_bytes == 0 {
            return Ok(0);
        }

        // Read SWA tail section via F_NOCACHE pread (<= 160 MiB for FP16, <= 28 MiB for WHT_K3V2!)
        let mut raw = vec![0u8; swa_total_bytes];
        self.file
            .read_exact_at(&mut raw, self.header.swa_tail_off)
            .map_err(|e| format!("pread swa_tail {}: {e}", self.path))?;

        let swa_slots: Vec<usize> = (0..N_SLOT).filter(|&s| eng.slot_kind[s].0).collect();
        let bases: Vec<(usize, usize)> = swa_slots
            .iter()
            .map(|&s| {
                let (kb, vb, _) = eng.kv_slot(s);
                (kb as usize, vb as usize)
            })
            .collect();
        let cap = eng.swa_cap.get();
        let kv_buf = eng.kv_swa.borrow();
        let dst_addr = kv_buf.contents().as_ptr() as usize;
        let lut = h2f_lut();

        let dc_bytes = if kv_fmt == KV_FMT_FP16 {
            0usize
        } else {
            IKV_N_SWA * NKV * HD * 2
        };
        let recent = swa_len.min(IKV_SWA_RECENT);
        let outer = swa_len - recent;
        let head_stride = if kv_fmt == KV_FMT_FP16 {
            swa_len * 512
        } else if kv_fmt == KV_FMT_WHT_KV4 || !tiered {
            swa_len * 132
        } else {
            outer * 68 + recent * 132
        };

        let next = AtomicUsize::new(0);
        let raw_ref = &raw;
        let bases_ref = &bases;

        std::thread::scope(|sc| {
            for _ in 0..N_THREADS {
                sc.spawn(|| {
                    let mut yk = [0.0f32; HD];
                    let mut yv = [0.0f32; HD];
                    let mut dc = [0.0f32; HD];
                    loop {
                        let si = next.fetch_add(1, Ordering::Relaxed);
                        if si >= IKV_N_SWA {
                            break;
                        }
                        let (kb, vb) = bases_ref[si];
                        for g in 0..NKV {
                            let dst_k_head =
                                unsafe { (dst_addr as *mut u16).add(kb + g * cap * HD) };
                            let dst_v_head =
                                unsafe { (dst_addr as *mut u16).add(vb + g * cap * HD) };
                            let h_off = dc_bytes + (si * NKV + g) * head_stride;
                            let src_head = &raw_ref[h_off..h_off + head_stride];

                            if kv_fmt == KV_FMT_FP16 {
                                for t in t_start..t_end {
                                    let ring_i = (dst_pos0 + (tail_base + t) - slice_t_start) % cap;
                                    let p_off = t * 512;
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            src_head.as_ptr().add(p_off),
                                            dst_k_head.add(ring_i * HD) as *mut u8,
                                            256,
                                        );
                                        std::ptr::copy_nonoverlapping(
                                            src_head.as_ptr().add(p_off + 256),
                                            dst_v_head.add(ring_i * HD) as *mut u8,
                                            256,
                                        );
                                    }
                                }
                            } else {
                                let dc_off = (si * NKV + g) * HD * 2;
                                for c in 0..HD {
                                    let h = u16::from_le_bytes([
                                        raw_ref[dc_off + c * 2],
                                        raw_ref[dc_off + c * 2 + 1],
                                    ]);
                                    dc[c] = lut[h as usize];
                                }
                                let signs_k = rademacher_signs(true, si, 0, g);
                                let signs_v = rademacher_signs(true, si, 1, g);
                                for t in t_start..t_end {
                                    let ring_i = (dst_pos0 + (tail_base + t) - slice_t_start) % cap;
                                    if kv_fmt == KV_FMT_WHT_KV4 || !tiered {
                                        let p_off = t * 132;
                                        unpack_rot_lm4(&src_head[p_off..p_off + 66], lut, &mut yk);
                                        unpack_rot_lm4(
                                            &src_head[p_off + 66..p_off + 132],
                                            lut,
                                            &mut yv,
                                        );
                                    } else if t < outer {
                                        let p_off = t * 68;
                                        unpack_rot_lm2(&src_head[p_off..p_off + 34], lut, &mut yk);
                                        unpack_rot_lm2(
                                            &src_head[p_off + 34..p_off + 68],
                                            lut,
                                            &mut yv,
                                        );
                                    } else {
                                        let p_off = outer * 68 + (t - outer) * 132;
                                        unpack_rot_lm4(&src_head[p_off..p_off + 66], lut, &mut yk);
                                        unpack_rot_lm4(
                                            &src_head[p_off + 66..p_off + 132],
                                            lut,
                                            &mut yv,
                                        );
                                    }
                                    let xk = rotate_inv(&yk, &signs_k);
                                    let xv = rotate_inv(&yv, &signs_v);
                                    let dk = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            dst_k_head.add(ring_i * HD),
                                            HD,
                                        )
                                    };
                                    let dv = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            dst_v_head.add(ring_i * HD),
                                            HD,
                                        )
                                    };
                                    for c in 0..HD {
                                        dk[c] = f32_to_f16(xk[c] + dc[c]);
                                        dv[c] = f32_to_f16(xv[c]);
                                    }
                                }
                            }
                        }
                    }
                });
            }
        });
        drop(kv_buf);
        Ok(swa_total_bytes as u64)
    }
    fn mount_swa_range_into_engine(
        &self,
        eng: &Engine,
        file_g_start: usize,
        loc_start: usize,
        loc_end: usize,
    ) -> Result<u64, String> {
        self.mount_swa_slice_into_engine(eng, file_g_start, 0, loc_start, loc_end)
    }
    fn mount_cs_into_engine(&self, eng: &Engine) -> Result<u64, String> {
        let cs_elems = N_SLOT * NCH * 3;
        let is_fp32 = (self.header.flags & IKV_FLAG_CS_FP32) != 0;
        let need_bytes = if is_fp32 { cs_elems * 4 } else { cs_elems * 2 };
        if self.header.cs_tail_len as usize != need_bytes {
            return Err(format!(
                "{}: cs_tail_len {} != expected {}",
                self.path, self.header.cs_tail_len, need_bytes
            ));
        }
        let mut raw = vec![0u8; need_bytes];
        self.file
            .read_exact_at(&mut raw, self.header.cs_tail_off)
            .map_err(|e| format!("pread cs_tail {}: {e}", self.path))?;
        let dst = eng.cs.contents().as_ptr() as *mut f32;
        if is_fp32 {
            unsafe {
                std::ptr::copy_nonoverlapping(raw.as_ptr(), dst as *mut u8, need_bytes);
            }
        } else {
            let lut = h2f_lut();
            let dst_sl = unsafe { std::slice::from_raw_parts_mut(dst, cs_elems) };
            for i in 0..cs_elems {
                let h = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                dst_sl[i] = lut[h as usize];
            }
        }
        Ok(need_bytes as u64)
    }
}

const N_SLOT: usize = IKV_N_FULL + IKV_N_SWA;

fn softcap(x: f32, c: f32) -> f32 {
    if c > 0.0 { c * (x / c).tanh() } else { x }
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| {
            if x > b.1 { (i, x) } else { b }
        })
        .0
}

fn kl_div(gt: &[f32], cand: &[f32]) -> f64 {
    let lse = |v: &[f32]| -> f64 {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let s: f64 = v.iter().map(|&x| ((x as f64) - m).exp()).sum();
        m + s.ln()
    };
    let (lg, lc) = (lse(gt), lse(cand));
    gt.iter()
        .zip(cand)
        .map(|(&g, &c)| {
            let log_pg = g as f64 - lg;
            let log_pc = c as f64 - lc;
            log_pg.exp() * (log_pg - log_pc)
        })
        .sum::<f64>()
        .max(0.0)
}

pub(crate) fn prefill_chunks(eng: &Engine, toks: &[u32], p0: usize, logits_end: bool) {
    if toks.is_empty() {
        return;
    }
    let chunk_sz = eng.chunk.min(4096);
    eng.ensure_batch(toks.len().min(chunk_sz));
    eng.set_tokens(p0, toks);
    let mut off = 0usize;
    while off < toks.len() {
        let t = (toks.len() - off).min(chunk_sz);
        let cb = eng.gpu.cmd();
        eng.encode_prefill(&cb, p0 + off, t, logits_end && (off + t == toks.len()), false);
        cb.commit();
        cb.waitUntilCompleted();
        off += t;
    }
}


pub(crate) struct PackMetrics {
    pub(crate) n_tokens: usize,
    #[allow(dead_code)]
    pub(crate) kv_format: u32,
    pub(crate) prefill_ms: f64,
    pub(crate) pack_write_ms: f64,
    pub(crate) raw_fp16_bytes: u64,
    pub(crate) ikv_file_bytes: u64,
    pub(crate) full_bytes: u64,
    pub(crate) swa_bytes: u64,
    pub(crate) sketch_bytes: u64,
    pub(crate) cs_bytes: u64,
    pub(crate) content_hash: u64,
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub(crate) enum PackOutcome {
    Done(PackMetrics),
    Preempted,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_tokens_to_ikv(
    eng: &Engine,
    tk: &Tokenizer,
    file_toks: &[u32],
    source_name: &str,
    content_hash: u64,
    out_path: &str,
    kv_format: u32,
) -> Result<PackMetrics, String> {
    pack_tokens_with_prefix(
        eng,
        &canonical_file_prefix(tk),
        file_toks,
        source_name,
        content_hash,
        out_path,
        kv_format,
    )
}

#[allow(clippy::too_many_arguments)]
fn pack_tokens_with_prefix(
    eng: &Engine,
    prefix_toks: &[u32],
    file_toks: &[u32],
    source_name: &str,
    content_hash: u64,
    out_path: &str,
    kv_format: u32,
) -> Result<PackMetrics, String> {
    static NEVER_PREEMPT: AtomicBool = AtomicBool::new(false);
    match pack_tokens_with_prefix_preemptible(
        eng,
        prefix_toks,
        file_toks,
        source_name,
        content_hash,
        out_path,
        kv_format,
        eng.chunk.min(4096),
        &NEVER_PREEMPT,
        |_, _| {},
    )? {
        PackOutcome::Done(m) => Ok(m),
        PackOutcome::Preempted => Err("unexpected preemption in non-preemptible pack".into()),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_tokens_to_ikv_preemptible(
    eng: &Engine,
    tk: &Tokenizer,
    file_toks: &[u32],
    source_name: &str,
    content_hash: u64,
    out_path: &str,
    kv_format: u32,
    chunk_toks: usize,
    should_preempt: &AtomicBool,
    on_progress: impl FnMut(usize, usize),
) -> Result<PackOutcome, String> {
    pack_tokens_with_prefix_preemptible(
        eng,
        &canonical_file_prefix(tk),
        file_toks,
        source_name,
        content_hash,
        out_path,
        kv_format,
        chunk_toks,
        should_preempt,
        on_progress,
    )
}

#[allow(clippy::too_many_arguments)]
fn pack_tokens_with_prefix_preemptible(
    eng: &Engine,
    prefix_toks: &[u32],
    file_toks: &[u32],
    source_name: &str,
    content_hash: u64,
    out_path: &str,
    kv_format: u32,
    chunk_toks: usize,
    should_preempt: &AtomicBool,
    mut on_progress: impl FnMut(usize, usize),
) -> Result<PackOutcome, String> {
    if should_preempt.load(Ordering::Acquire) {
        return Ok(PackOutcome::Preempted);
    }
    if eng.kv8 || eng.tier_on() {
        return Err("kv-pack requires exact FP16 in-memory KV cache (disable --kv8 and --kv-disk)".into());
    }
    let n_toks = file_toks.len();
    if n_toks == 0 {
        return Err("cannot pack an empty token sequence".into());
    }

    let p_len = prefix_toks.len();
    let total_len = p_len + n_toks;
    if total_len > eng.max_ctx {
        return Err(format!(
            "document ({n_toks} tok + {p_len} prefix = {total_len} tok) exceeds engine max_ctx={}; pass -c {}",
            eng.max_ctx,
            total_len.div_ceil(64) * 64
        ));
    }
    if IKV_N_FULL * 2 * NKV * total_len * HD >= u32::MAX as usize {
        return Err(format!(
            "document length {total_len} exceeds 32-bit dense Engine KV addressing limit"
        ));
    }

    // 1. Streaming prefill in `eff_chunk`-token chunks with tail-trim disabled so final KV & CS are exact.
    let eff_chunk = chunk_toks.min(eng.chunk).clamp(32, 4096);
    let prev_tail = eng.tail.get();
    eng.tail.set(false);
    eng.reset();
    eng.reserve(total_len, false);
    eng.ensure_batch(total_len.min(eff_chunk));

    let t_pf = Instant::now();
    if !prefix_toks.is_empty() {
        eng.set_tokens(0, prefix_toks);
        let mut off = 0usize;
        while off < prefix_toks.len() {
            if should_preempt.load(Ordering::Acquire) {
                eng.release_batch();
                eng.tail.set(prev_tail);
                return Ok(PackOutcome::Preempted);
            }
            let t = (prefix_toks.len() - off).min(eff_chunk);
            let cb = eng.gpu.cmd();
            eng.encode_prefill(&cb, off, t, false, false);
            cb.commit();
            cb.waitUntilCompleted();
            off += t;
        }
    }

    eng.set_tokens(p_len, file_toks);
    on_progress(0, n_toks);
    let mut off = 0usize;
    while off < n_toks {
        if should_preempt.load(Ordering::Acquire) {
            eng.release_batch();
            eng.tail.set(prev_tail);
            return Ok(PackOutcome::Preempted);
        }
        let t = (n_toks - off).min(eff_chunk);
        let cb = eng.gpu.cmd();
        eng.encode_prefill(&cb, p_len + off, t, false, false);
        cb.commit();
        cb.waitUntilCompleted();
        off += t;
        on_progress(off, n_toks);
    }
    let prefill_ms = t_pf.elapsed().as_secs_f64() * 1e3;
    // Immediately release batch prefill scratch arena so RAM stays minimal during compression!
    eng.release_batch();
    eng.tail.set(prev_tail);

    if should_preempt.load(Ordering::Acquire) {
        return Ok(PackOutcome::Preempted);
    }

    let t_pack = Instant::now();
    let lut = h2f_lut();
    let full_slots: Vec<usize> = (0..N_SLOT).filter(|&s| !eng.slot_kind[s].0).collect();
    let swa_slots: Vec<usize> = (0..N_SLOT).filter(|&s| eng.slot_kind[s].0).collect();
    if full_slots.len() != IKV_N_FULL || swa_slots.len() != IKV_N_SWA {
        return Err("unexpected Inkling slot counts".into());
    }

    let full_bases: Vec<(usize, usize)> = full_slots
        .iter()
        .map(|&s| {
            let (kb, vb, _) = eng.kv_slot(s);
            (kb as usize, vb as usize)
        })
        .collect();
    let swa_bases: Vec<(usize, usize)> = swa_slots
        .iter()
        .map(|&s| {
            let (kb, vb, _) = eng.kv_slot(s);
            (kb as usize, vb as usize)
        })
        .collect();

    let full_cap = eng.full_cap.get();
    let swa_cap = eng.swa_cap.get();
    let swa_tail_len = n_toks.min(EXT);
    let n_pages = n_toks.div_ceil(IKV_PAGE_TOKS);

    // 2. Compute per-(full_slot, kv_head) DC key mean directly from unified memory (64 KiB scratch!)
    let mut dc_mean = vec![0.0f32; IKV_N_FULL * NKV * HD];
    let mut dc_mean_f16 = vec![0u16; IKV_N_FULL * NKV * HD];
    if kv_format != KV_FMT_FP16 {
        let fkv = eng.kv_full.borrow();
        let src_addr = fkv.contents().as_ptr() as usize;
        let dc_ptr = dc_mean.as_mut_ptr() as usize;
        let dc_h_ptr = dc_mean_f16.as_mut_ptr() as usize;
        let next = AtomicUsize::new(0);
        let bases_ref = &full_bases;
        std::thread::scope(|sc| {
            for _ in 0..N_THREADS {
                sc.spawn(|| {
                    let mut sum = [0.0f64; HD];
                    loop {
                        let task = next.fetch_add(1, Ordering::Relaxed);
                        if task >= IKV_N_FULL * NKV {
                            break;
                        }
                        let fi = task / NKV;
                        let g = task % NKV;
                        let (kb, _) = bases_ref[fi];
                        sum.fill(0.0);
                        let head_ptr = unsafe { (src_addr as *const u16).add(kb + g * full_cap * HD) };
                        for i in 0..n_toks {
                            let row = unsafe {
                                std::slice::from_raw_parts(head_ptr.add((p_len + i) * HD), HD)
                            };
                            for c in 0..HD {
                                sum[c] += lut[row[c] as usize] as f64;
                            }
                        }
                        let inv = 1.0 / n_toks as f64;
                        let out_f = unsafe {
                            std::slice::from_raw_parts_mut((dc_ptr as *mut f32).add(task * HD), HD)
                        };
                        let out_h = unsafe {
                            std::slice::from_raw_parts_mut((dc_h_ptr as *mut u16).add(task * HD), HD)
                        };
                        for c in 0..HD {
                            let h = f32_to_f16((sum[c] * inv) as f32);
                            out_h[c] = h;
                            out_f[c] = lut[h as usize]; // use quantized f16 DC mean so encoder & decoder match identically!
                        }
                    }
                });
            }
        });
        drop(fkv);
    }

    // 3. Plan exact 4096-byte aligned layout for all 6 sections
    let mut flags = 0u32;
    if kv_format == KV_FMT_FP16 {
        flags |= IKV_FLAG_CS_FP32;
    }
    if !prefix_toks.is_empty() {
        flags |= IKV_FLAG_PREFIX_CONDITIONED;
    }
    if kv_format == KV_FMT_WHT_K3V2 {
        flags |= IKV_FLAG_SWA_TIERED;
    }

    let mut name_len = source_name.len().min(MAX_SOURCE_NAME_BYTES);
    while name_len > 0 && !source_name.is_char_boundary(name_len) {
        name_len -= 1;
    }
    let hdr_bytes = align_up((FIXED_HEADER_BYTES + name_len) as u64, IKV_ALIGN);

    let tokens_off = hdr_bytes;
    let tokens_len = (n_toks as u64) * 4;

    let dc_mean_off = align_up(tokens_off + tokens_len, IKV_ALIGN);
    let dc_mean_len = (IKV_N_FULL * NKV * HD * 2) as u64;

    let pair_b = full_pair_bytes(kv_format);
    let page_b = full_page_stride_bytes(kv_format, IKV_N_FULL, NKV, IKV_PAGE_TOKS);
    let full_pages_off = align_up(dc_mean_off + dc_mean_len, IKV_ALIGN);
    let full_pages_len = (n_pages as u64) * (page_b as u64);

    let page_sketch_off = align_up(full_pages_off + full_pages_len, IKV_ALIGN);
    let page_sketch_len = (n_pages * IKV_N_FULL * NKV * IKV_PAGE_SKETCH_BYTES) as u64;

    let swa_recent = swa_tail_len.min(IKV_SWA_RECENT);
    let swa_outer = swa_tail_len - swa_recent;
    let swa_dc_bytes = if kv_format == KV_FMT_FP16 {
        0usize
    } else {
        IKV_N_SWA * NKV * HD * 2
    };
    let swa_head_stride = if kv_format == KV_FMT_FP16 {
        swa_tail_len * 512
    } else if kv_format == KV_FMT_WHT_KV4 {
        swa_tail_len * 132
    } else {
        swa_outer * 68 + swa_recent * 132
    };
    let swa_tail_off = align_up(page_sketch_off + page_sketch_len, IKV_ALIGN);
    let swa_tail_len_bytes = (swa_dc_bytes + IKV_N_SWA * NKV * swa_head_stride) as u64;

    let cs_elems = N_SLOT * NCH * 3;
    let cs_tail_off = align_up(swa_tail_off + swa_tail_len_bytes, IKV_ALIGN);
    let cs_tail_len = if (flags & IKV_FLAG_CS_FP32) != 0 {
        (cs_elems * 4) as u64
    } else {
        (cs_elems * 2) as u64
    };

    let header = IkvHeader {
        magic: IKV_MAGIC,
        version: IKV_VERSION,
        flags,
        kv_format,
        n_tokens: n_toks as u64,
        swa_tail_len: swa_tail_len as u32,
        n_full_slots: IKV_N_FULL as u32,
        n_swa_slots: IKV_N_SWA as u32,
        nkv: NKV as u32,
        hd: HD as u32,
        page_toks: IKV_PAGE_TOKS as u32,
        content_hash,
        model_vocab: eng.n_vocab as u32,
        source_name_len: name_len as u32,
        tokens_off,
        tokens_len,
        dc_mean_off,
        dc_mean_len,
        full_pages_off,
        full_pages_len,
        page_sketch_off,
        page_sketch_len,
        swa_tail_off,
        swa_tail_len_bytes,
        cs_tail_off,
        cs_tail_len,
        source_name: source_name[..name_len].to_string(),
    };

    // 4. Open atomic temp file next to out_path (with F_NOCACHE so packing big archives never bloats page cache!)
    let out_p = Path::new(out_path);
    if let Some(parent) = out_p.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = format!("{out_path}.tmp.{}.{seq}", std::process::id());
    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&tmp_path)
        .map_err(|e| format!("create temp {tmp_path}: {e}"))?;
    unsafe {
        libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
    }

    let write_res: Result<u64, String> = (|| {
        let mut w = BufWriter::with_capacity(4 << 20, file);
        let mut pos = 0u64;

        // [0] Header (4096-aligned)
        let hdr_page = header.serialize_page();
        debug_assert_eq!(hdr_page.len() as u64, hdr_bytes);
        w.write_all(&hdr_page).map_err(|e| format!("write header: {e}"))?;
        pos += hdr_page.len() as u64;

        // [1] Tokens
        debug_assert_eq!(pos, tokens_off);
        for &t in file_toks {
            w.write_all(&t.to_le_bytes())
                .map_err(|e| format!("write tokens: {e}"))?;
        }
        pos += tokens_len;
        write_pad_to_4k(&mut w, &mut pos)?;

        // [2] DC key means
        debug_assert_eq!(pos, dc_mean_off);
        for &h in &dc_mean_f16 {
            w.write_all(&h.to_le_bytes())
                .map_err(|e| format!("write dc_mean: {e}"))?;
        }
        pos += dc_mean_len;
        write_pad_to_4k(&mut w, &mut pos)?;

        // [3] Full-attention pages (streamed in <= STREAM_PAGE_BATCH page batches, building PageSketches simultaneously!)
        debug_assert_eq!(pos, full_pages_off);
        let mut sketches = vec![PageSketch::default(); n_pages * IKV_N_FULL * NKV];
        let batch_pages = STREAM_PAGE_BATCH.min(n_pages).max(1);
        let mut page_buf = vec![0u8; batch_pages * page_b];
        let head_b = IKV_PAGE_TOKS * pair_b;
        let slot_b = NKV * head_b;

        {
            let fkv = eng.kv_full.borrow();
            let src_addr = fkv.contents().as_ptr() as usize;
            let bases_ref = &full_bases;
            let dc_ref = &dc_mean;

            let mut p_cur = 0usize;
            while p_cur < n_pages {
                if should_preempt.load(Ordering::Acquire) {
                    return Err("__IKV_PREEMPTED__".to_string());
                }
                let n_p = (n_pages - p_cur).min(batch_pages);
                let out_slice = &mut page_buf[..n_p * page_b];
                out_slice.fill(0);
                let out_addr = out_slice.as_mut_ptr() as usize;
                let sk_addr = sketches.as_mut_ptr() as usize;
                let n_tasks = n_p * IKV_N_FULL * NKV;
                let next = AtomicUsize::new(0);

                std::thread::scope(|sc| {
                    for _ in 0..N_THREADS.min(n_tasks) {
                        sc.spawn(|| {
                            let mut xk = [0.0f32; HD];
                            let mut xv = [0.0f32; HD];
                            let mut s0_k = [0.0f64; HD];
                            let mut s1_k = [0.0f64; HD];
                            let mut bg_k = [0.0f64; HD];
                            let mut bg_v = [0.0f64; HD];
                            let mut tmp = [0.0f32; HD];
                            loop {
                                let task = next.fetch_add(1, Ordering::Relaxed);
                                if task >= n_tasks {
                                    break;
                                }
                                let lp = task / (IKV_N_FULL * NKV);
                                let rem = task % (IKV_N_FULL * NKV);
                                let fi = rem / NKV;
                                let g = rem % NKV;
                                let page_idx = p_cur + lp;
                                let tok_p0 = page_idx * IKV_PAGE_TOKS;
                                let valid = (n_toks - tok_p0).min(IKV_PAGE_TOKS);

                                let (kb, vb) = bases_ref[fi];
                                let src_k_head =
                                    unsafe { (src_addr as *const u16).add(kb + g * full_cap * HD) };
                                let src_v_head =
                                    unsafe { (src_addr as *const u16).add(vb + g * full_cap * HD) };
                                let dst_head = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (out_addr as *mut u8)
                                            .add(lp * page_b + fi * slot_b + g * head_b),
                                        head_b,
                                    )
                                };

                                let signs_k = rademacher_signs(false, fi, 0, g);
                                let signs_v = rademacher_signs(false, fi, 1, g);
                                let dc = &dc_ref[(fi * NKV + g) * HD..(fi * NKV + g + 1) * HD];

                                s0_k.fill(0.0);
                                s1_k.fill(0.0);
                                bg_k.fill(0.0);
                                bg_v.fill(0.0);

                                for t in 0..valid {
                                    let gpos = p_len + tok_p0 + t;
                                    let kr = unsafe {
                                        std::slice::from_raw_parts(src_k_head.add(gpos * HD), HD)
                                    };
                                    let vr = unsafe {
                                        std::slice::from_raw_parts(src_v_head.add(gpos * HD), HD)
                                    };

                                    for c in 0..HD {
                                        let kc = lut[kr[c] as usize] - dc[c];
                                        let vc = lut[vr[c] as usize];
                                        xk[c] = kc;
                                        xv[c] = vc;
                                        bg_k[c] += kc as f64;
                                        bg_v[c] += vc as f64;
                                        if t < 32 {
                                            s0_k[c] += kc as f64;
                                        } else {
                                            s1_k[c] += kc as f64;
                                        }
                                    }

                                    let p_off = t * pair_b;
                                    if kv_format == KV_FMT_FP16 {
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                kr.as_ptr() as *const u8,
                                                dst_head.as_mut_ptr().add(p_off),
                                                256,
                                            );
                                            std::ptr::copy_nonoverlapping(
                                                vr.as_ptr() as *const u8,
                                                dst_head.as_mut_ptr().add(p_off + 256),
                                                256,
                                            );
                                        }
                                    } else {
                                        let yk = rotate_fwd(&xk, &signs_k);
                                        let yv = rotate_fwd(&xv, &signs_v);
                                        if kv_format == KV_FMT_WHT_KV4 {
                                            pack_rot_lm4(&yk, &mut dst_head[p_off..p_off + 66]);
                                            pack_rot_lm4(
                                                &yv,
                                                &mut dst_head[p_off + 66..p_off + 132],
                                            );
                                        } else {
                                            pack_rot_lm3(&yk, &mut dst_head[p_off..p_off + 50]);
                                            pack_rot_lm2(&yv, &mut dst_head[p_off + 50..p_off + 84]);
                                        }
                                    }
                                }

                                // Compute compact PageSketch (sub-block WHT-2bit sketches + bg_k/bg_v + radius)
                                let n0 = valid.min(32).max(1) as f64;
                                let n1 = valid.saturating_sub(32) as f64;
                                let nv = valid.max(1) as f64;

                                let mut k_mean_c = [0.0f32; HD];
                                for c in 0..HD {
                                    k_mean_c[c] = (bg_k[c] / nv) as f32;
                                }
                                let mut max_r2 = 0.0f32;
                                for t in 0..valid {
                                    let gpos = p_len + tok_p0 + t;
                                    let kr = unsafe {
                                        std::slice::from_raw_parts(src_k_head.add(gpos * HD), HD)
                                    };
                                    let mut d2 = 0.0f32;
                                    for c in 0..HD {
                                        let df = (lut[kr[c] as usize] - dc[c]) - k_mean_c[c];
                                        d2 += df * df;
                                    }
                                    if d2 > max_r2 {
                                        max_r2 = d2;
                                    }
                                }

                                let sk = unsafe {
                                    &mut *(sk_addr as *mut PageSketch)
                                        .add((page_idx * IKV_N_FULL + fi) * NKV + g)
                                };
                                for c in 0..HD {
                                    tmp[c] = (s0_k[c] / n0) as f32;
                                }
                                let r0 = rotate_fwd(&tmp, &signs_k);
                                pack_rot_lm2(&r0, &mut sk.sub_k0);

                                if n1 > 0.0 {
                                    for c in 0..HD {
                                        tmp[c] = (s1_k[c] / n1) as f32;
                                    }
                                    let r1 = rotate_fwd(&tmp, &signs_k);
                                    pack_rot_lm2(&r1, &mut sk.sub_k1);
                                } else {
                                    sk.sub_k1.fill(0);
                                }

                                let r_bgk = rotate_fwd(&k_mean_c, &signs_k);
                                pack_rot_lm2(&r_bgk, &mut sk.bg_k);

                                for c in 0..HD {
                                    tmp[c] = (bg_v[c] / nv) as f32;
                                }
                                let r_bgv = rotate_fwd(&tmp, &signs_v);
                                pack_rot_lm2(&r_bgv, &mut sk.bg_v);

                                sk.k_radius = f32_to_f16(max_r2.sqrt());
                                sk.valid_count = valid as u16;
                                sk.pad = 0;
                            }
                        });
                    }
                });

                w.write_all(out_slice)
                    .map_err(|e| format!("write full_pages batch: {e}"))?;
                pos += out_slice.len() as u64;
                p_cur += n_p;
            }
        }
        drop(page_buf);
        write_pad_to_4k(&mut w, &mut pos)?;

        // [4] Page sketches
        debug_assert_eq!(pos, page_sketch_off);
        let sk_bytes = unsafe {
            std::slice::from_raw_parts(
                sketches.as_ptr() as *const u8,
                sketches.len() * IKV_PAGE_SKETCH_BYTES,
            )
        };
        w.write_all(sk_bytes)
            .map_err(|e| format!("write page_sketch: {e}"))?;
        pos += sk_bytes.len() as u64;
        drop(sketches);
        write_pad_to_4k(&mut w, &mut pos)?;

        // [5] SWA tail (ONLY the last min(n_tokens, 1024) tokens across 40 SWA slots!)
        debug_assert_eq!(pos, swa_tail_off);
        let mut swa_buf = vec![0u8; swa_tail_len_bytes as usize];
        {
            let skv = eng.kv_swa.borrow();
            let src_addr = skv.contents().as_ptr() as usize;
            let dst_addr = swa_buf.as_mut_ptr() as usize;
            let tail_g0 = p_len + n_toks - swa_tail_len;
            let next = AtomicUsize::new(0);
            let bases_ref = &swa_bases;

            std::thread::scope(|sc| {
                for _ in 0..N_THREADS {
                    sc.spawn(|| {
                        let mut xk = [0.0f32; HD];
                        let mut xv = [0.0f32; HD];
                        let mut sum = [0.0f64; HD];
                        let mut dc = [0.0f32; HD];
                        loop {
                            let si = next.fetch_add(1, Ordering::Relaxed);
                            if si >= IKV_N_SWA {
                                break;
                            }
                            let (kb, vb) = bases_ref[si];
                            for g in 0..NKV {
                                let src_k_head =
                                    unsafe { (src_addr as *const u16).add(kb + g * swa_cap * HD) };
                                let src_v_head =
                                    unsafe { (src_addr as *const u16).add(vb + g * swa_cap * HD) };
                                let dst_head = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (dst_addr as *mut u8)
                                            .add(swa_dc_bytes + (si * NKV + g) * swa_head_stride),
                                        swa_head_stride,
                                    )
                                };

                                if kv_format == KV_FMT_FP16 {
                                    for t in 0..swa_tail_len {
                                        let ring_i = (tail_g0 + t) % swa_cap;
                                        let p_off = t * 512;
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                src_k_head.add(ring_i * HD) as *const u8,
                                                dst_head.as_mut_ptr().add(p_off),
                                                256,
                                            );
                                            std::ptr::copy_nonoverlapping(
                                                src_v_head.add(ring_i * HD) as *const u8,
                                                dst_head.as_mut_ptr().add(p_off + 256),
                                                256,
                                            );
                                        }
                                    }
                                } else {
                                    // Compute per-head SWA DC key mean (80 KiB total across all 320 heads!)
                                    sum.fill(0.0);
                                    for t in 0..swa_tail_len {
                                        let ring_i = (tail_g0 + t) % swa_cap;
                                        let kr = unsafe {
                                            std::slice::from_raw_parts(
                                                src_k_head.add(ring_i * HD),
                                                HD,
                                            )
                                        };
                                        for c in 0..HD {
                                            sum[c] += lut[kr[c] as usize] as f64;
                                        }
                                    }
                                    let inv = 1.0 / swa_tail_len.max(1) as f64;
                                    let dc_dst = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (dst_addr as *mut u8)
                                                .add((si * NKV + g) * HD * 2),
                                            HD * 2,
                                        )
                                    };
                                    for c in 0..HD {
                                        let h = f32_to_f16((sum[c] * inv) as f32);
                                        let hb = h.to_le_bytes();
                                        dc_dst[c * 2] = hb[0];
                                        dc_dst[c * 2 + 1] = hb[1];
                                        dc[c] = lut[h as usize];
                                    }

                                    let signs_k = rademacher_signs(true, si, 0, g);
                                    let signs_v = rademacher_signs(true, si, 1, g);
                                    for t in 0..swa_tail_len {
                                        let ring_i = (tail_g0 + t) % swa_cap;
                                        let kr = unsafe {
                                            std::slice::from_raw_parts(
                                                src_k_head.add(ring_i * HD),
                                                HD,
                                            )
                                        };
                                        let vr = unsafe {
                                            std::slice::from_raw_parts(
                                                src_v_head.add(ring_i * HD),
                                                HD,
                                            )
                                        };
                                        for c in 0..HD {
                                            xk[c] = lut[kr[c] as usize] - dc[c];
                                            xv[c] = lut[vr[c] as usize];
                                        }
                                        let yk = rotate_fwd(&xk, &signs_k);
                                        let yv = rotate_fwd(&xv, &signs_v);
                                        if kv_format == KV_FMT_WHT_KV4 {
                                            let p_off = t * 132;
                                            pack_rot_lm4(&yk, &mut dst_head[p_off..p_off + 66]);
                                            pack_rot_lm4(
                                                &yv,
                                                &mut dst_head[p_off + 66..p_off + 132],
                                            );
                                        } else if t < swa_outer {
                                            let p_off = t * 68;
                                            pack_rot_lm2(&yk, &mut dst_head[p_off..p_off + 34]);
                                            pack_rot_lm2(
                                                &yv,
                                                &mut dst_head[p_off + 34..p_off + 68],
                                            );
                                        } else {
                                            let p_off = swa_outer * 68 + (t - swa_outer) * 132;
                                            pack_rot_lm4(&yk, &mut dst_head[p_off..p_off + 66]);
                                            pack_rot_lm4(
                                                &yv,
                                                &mut dst_head[p_off + 66..p_off + 132],
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    });
                }
            });
        }
        w.write_all(&swa_buf)
            .map_err(|e| format!("write swa_tail: {e}"))?;
        pos += swa_buf.len() as u64;
        drop(swa_buf);
        write_pad_to_4k(&mut w, &mut pos)?;

        // [6] CS tail (48 * NCH * 3 in FP16 = 1.83 MiB, or FP32 = 3.66 MiB for exact archival FP16)
        debug_assert_eq!(pos, cs_tail_off);
        let cs_src = unsafe {
            std::slice::from_raw_parts(eng.cs.contents().as_ptr() as *const f32, cs_elems)
        };
        if (flags & IKV_FLAG_CS_FP32) != 0 {
            let cs_bytes = unsafe {
                std::slice::from_raw_parts(eng.cs.contents().as_ptr() as *const u8, cs_elems * 4)
            };
            w.write_all(cs_bytes)
                .map_err(|e| format!("write cs_tail fp32: {e}"))?;
        } else {
            let mut cs_h = vec![0u8; cs_elems * 2];
            for (i, &v) in cs_src.iter().enumerate() {
                let hb = f32_to_f16(v).to_le_bytes();
                cs_h[i * 2] = hb[0];
                cs_h[i * 2 + 1] = hb[1];
            }
            w.write_all(&cs_h)
                .map_err(|e| format!("write cs_tail fp16: {e}"))?;
        }
        pos += cs_tail_len;
        write_pad_to_4k(&mut w, &mut pos)?;
        w.flush().map_err(|e| format!("flush {tmp_path}: {e}"))?;
        Ok(pos)
    })();

    let ikv_file_bytes = match write_res {
        Ok(sz) => {
            if should_preempt.load(Ordering::Acquire) {
                let _ = std::fs::remove_file(&tmp_path);
                return Ok(PackOutcome::Preempted);
            }
            std::fs::rename(&tmp_path, out_path)
                .map_err(|e| {
                    let _ = std::fs::remove_file(&tmp_path);
                    format!("rename {tmp_path} -> {out_path}: {e}")
                })?;
            sz
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp_path);
            if e == "__IKV_PREEMPTED__" {
                return Ok(PackOutcome::Preempted);
            }
            return Err(e);
        }
    };

    let pack_write_ms = t_pack.elapsed().as_secs_f64() * 1e3;
    let raw_fp16_bytes = (IKV_N_FULL * n_toks + IKV_N_SWA * swa_tail_len) as u64 * 4096
        + (N_SLOT * NCH * 3 * 4) as u64;

    Ok(PackOutcome::Done(PackMetrics {
        n_tokens: n_toks,
        kv_format,
        prefill_ms,
        pack_write_ms,
        raw_fp16_bytes,
        ikv_file_bytes,
        full_bytes: full_pages_len,
        swa_bytes: swa_tail_len_bytes,
        sketch_bytes: page_sketch_len,
        cs_bytes: cs_tail_len,
        content_hash,
    }))
}


pub(crate) struct StitchTiming {
    pub(crate) mounted_tokens: usize,
    pub(crate) mount_decode_ms: f64,
    pub(crate) seam_ms: f64,
    pub(crate) disk_bytes_read: u64,
    pub(crate) swa_files_skipped: usize,
    pub(crate) end_pos: usize,
}

pub(crate) fn stitch_mounted_ikvs(
    eng: &Engine,
    cartridges: &[MountedIkv],
    start_pos: usize,
    recompute_seam: usize,
) -> Result<StitchTiming, String> {
    let total_file_toks: usize = cartridges.iter().map(|c| c.n_tokens()).sum();
    let total_end = start_pos + total_file_toks;
    let swa_win_start = total_end.saturating_sub(EXT);

    let mut mount_decode_ms = 0.0f64;
    let mut seam_ms = 0.0f64;
    let mut disk_bytes_read = 0u64;
    let mut swa_files_skipped = 0usize;

    let prev_tail = eng.tail.get();
    if recompute_seam > 0 {
        eng.tail.set(false);
        eng.ensure_batch(recompute_seam.min(eng.chunk));
    }

    let mut g_cur = start_pos;
    let k_files = cartridges.len();
    for (idx, cart) in cartridges.iter().enumerate() {
        let f_len = cart.n_tokens();
        let g_end = g_cur + f_len;
        let is_last = idx + 1 == k_files;

        if recompute_seam == 0 {
            let t0 = Instant::now();
            // 1. Mount Full KV (all tokens of this file)
            disk_bytes_read += cart.mount_full_into_engine(eng, g_cur, 0)?;

            // 2. Mount SWA tail ONLY if this file overlaps the live [total_end - 1024 .. total_end) window!
            let ov_start = g_cur.max(swa_win_start);
            if ov_start < g_end {
                let loc_start = ov_start - g_cur;
                disk_bytes_read += cart.mount_swa_range_into_engine(eng, g_cur, loc_start, f_len)?;
            } else {
                swa_files_skipped += 1;
            }

            // 3. Mount conv-state tail ONLY from the very last file!
            if is_last {
                disk_bytes_read += cart.mount_cs_into_engine(eng)?;
            }
            mount_decode_ms += t0.elapsed().as_secs_f64() * 1e3;
        } else {
            // Seam refresh path: recompute first `s_n` boundary tokens of this file with real preceding context!
            let s_n = recompute_seam.min(f_len);
            let t_s = Instant::now();
            let seam_toks = cart.read_tokens_prefix(s_n)?;
            prefill_chunks(eng, &seam_toks, g_cur, false);
            seam_ms += t_s.elapsed().as_secs_f64() * 1e3;

            let t_m = Instant::now();
            // Mount remaining Full KV [s_n .. f_len)
            if s_n < f_len {
                disk_bytes_read += cart.mount_full_into_engine(eng, g_cur, s_n)?;
            }

            // SWA tail is needed either because a subsequent file will refresh its seam OR because
            // this file overlaps the final live SWA window `[swa_win_start .. total_end)`.
            let need_swa_for_next = !is_last;
            let ov_start = g_cur.max(swa_win_start);
            if need_swa_for_next || ov_start < g_end {
                let mut loc_from = s_n.max(f_len.saturating_sub(EXT));
                if !need_swa_for_next {
                    loc_from = loc_from.max(ov_start.saturating_sub(g_cur));
                }
                if loc_from < f_len {
                    disk_bytes_read +=
                        cart.mount_swa_range_into_engine(eng, g_cur, loc_from, f_len)?;
                }
            } else {
                swa_files_skipped += 1;
            }

            // Restore end conv-state of this file (unless the seam covered the entire file)
            if s_n < f_len {
                disk_bytes_read += cart.mount_cs_into_engine(eng)?;
            }
            mount_decode_ms += t_m.elapsed().as_secs_f64() * 1e3;
        }

        g_cur = g_end;
    }

    if recompute_seam > 0 {
        eng.tail.set(prev_tail);
    }

    Ok(StitchTiming {
        mounted_tokens: total_file_toks,
        mount_decode_ms,
        seam_ms,
        disk_bytes_read,
        swa_files_skipped,
        end_pos: total_end,
    })
}

pub(crate) fn stitch_ikv_into_kv256k(
    eng: &Engine,
    pool: &mut Kv256kPool,
    sess: &mut Kv256kSession,
    cart: &MountedIkv,
) -> Result<StitchTiming, String> {
    let f_len = cart.n_tokens();
    if f_len == 0 {
        return Err("cannot mount empty .ikv cartridge".into());
    }
    let start_pos = sess.pos;
    let end_pos = start_pos + f_len;
    if end_pos + 64 >= pool.cfg.max_ctx {
        return Err(format!(
            "mounting {} ({f_len} tok) would exceed Kv256k ctx {} (current {})",
            cart.header.source_name, pool.cfg.max_ctx, start_pos
        ));
    }
    if f_len > eng.max_ctx {
        return Err(format!(
            "cartridge {} ({f_len} tok) exceeds transient unpack capacity ({} tok)",
            cart.header.source_name, eng.max_ctx
        ));
    }

    let t0 = Instant::now();
    // Ensure `eng.swa_cap == EXT (1024)` and `eng.full_cap >= f_len` for exact ring/linear unpack
    eng.reserve(f_len.max(EXT).min(eng.max_ctx), false);

    let mut disk_bytes_read = 0u64;
    // 1. Unpack Full KV into transient `eng.kv_full[0..f_len)`
    disk_bytes_read += cart.mount_full_into_engine(eng, 0, 0)?;

    // 2. Unpack SWA tail for global range `[swa_first .. end_pos)` into `eng.kv_swa` at `p % EXT`
    let swa_win_start = end_pos.saturating_sub(EXT);
    let swa_first = start_pos.max(swa_win_start);
    let swa_nkeys = end_pos - swa_first;
    let swa_loc_start = swa_first - start_pos;
    if swa_nkeys > 0 {
        disk_bytes_read += cart.mount_swa_range_into_engine(eng, start_pos, swa_loc_start, f_len)?;
    }

    // 3. Unpack CS tail into `eng.cs`
    disk_bytes_read += cart.mount_cs_into_engine(eng)?;

    // 4. Compress & append straight into `Kv256kPool` (with shared `pool.k_dc_mean`, `WHT-2bit-sketch`,
    //    Tiered-SWA graduation, and FP16 CS rotation!)
    pool.append_fp16_kv_from_engine(sess, 0, f_len, swa_first, swa_nkeys, true)?;

    // 5. Immediately release transient dense FP16 scratch!
    eng.shrink_kv();

    Ok(StitchTiming {
        mounted_tokens: f_len,
        mount_decode_ms: t0.elapsed().as_secs_f64() * 1e3,
        seam_ms: 0.0,
        disk_bytes_read,
        swa_files_skipped: 0,
        end_pos,
    })
}

pub fn stitch_ikv_slice_dense(
    eng: &Engine,
    cart: &MountedIkv,
    pos: usize,
    t_start: usize,
    t_end: usize,
    load_eof_swa_and_cs: bool,
) -> Result<SliceStitchStats, String> {
    let n_toks = cart.n_tokens();
    if t_start >= t_end || t_end > n_toks {
        return Err(format!(
            "invalid slice [{t_start}..{t_end}) for {} ({n_toks} tok)",
            cart.header.source_name
        ));
    }
    let len = t_end - t_start;
    if load_eof_swa_and_cs && !(t_end == n_toks && (len >= EXT || t_start == 0)) {
        return Err(format!(
            "load_eof_swa_and_cs requires EOF slice with len >= {EXT} or t_start == 0 (got [{t_start}..{t_end}) / {n_toks})"
        ));
    }
    let end_pos = pos + len;
    if end_pos + 64 > eng.max_ctx {
        return Err(format!(
            "stitching {} slice ({len} tok) exceeds dense ctx {} (current {pos})",
            cart.header.source_name, eng.max_ctx
        ));
    }

    let t0 = Instant::now();
    eng.reserve(end_pos.max(EXT).min(eng.max_ctx), true);

    let (pages_read, mut disk_bytes_read) =
        cart.mount_full_slice_into_engine(eng, pos, t_start, t_end)?;
    let slice_toks = cart.read_tokens_range(t_start, t_end)?;
    eng.set_tokens(pos, &slice_toks);

    if load_eof_swa_and_cs {
        let swa_win_start = end_pos.saturating_sub(EXT);
        let swa_first = pos.max(swa_win_start);
        let loc_start = t_start + (swa_first - pos);
        disk_bytes_read += cart.mount_swa_slice_into_engine(eng, pos, t_start, loc_start, t_end)?;
        disk_bytes_read += cart.mount_cs_into_engine(eng)?;
    } else {
        let cs_bytes = eng.cs.length();
        unsafe {
            std::ptr::write_bytes(eng.cs.contents().as_ptr() as *mut u8, 0, cs_bytes);
        }
    }

    Ok(SliceStitchStats {
        stitched_tokens: len,
        pages_read,
        disk_bytes_read,
        loaded_eof_swa_and_cs: load_eof_swa_and_cs,
        stitch_ms: t0.elapsed().as_secs_f64() * 1e3,
        end_pos,
    })
}

pub fn stitch_ikv_slice_kv256k(
    eng: &Engine,
    pool: &mut Kv256kPool,
    sess: &mut Kv256kSession,
    cart: &MountedIkv,
    t_start: usize,
    t_end: usize,
    load_eof_swa_and_cs: bool,
) -> Result<SliceStitchStats, String> {
    let n_toks = cart.n_tokens();
    if t_start >= t_end || t_end > n_toks {
        return Err(format!(
            "invalid slice [{t_start}..{t_end}) for {} ({n_toks} tok)",
            cart.header.source_name
        ));
    }
    let len = t_end - t_start;
    if load_eof_swa_and_cs && !(t_end == n_toks && (len >= EXT || t_start == 0)) {
        return Err(format!(
            "load_eof_swa_and_cs requires EOF slice with len >= {EXT} or t_start == 0 (got [{t_start}..{t_end}) / {n_toks})"
        ));
    }
    let start_pos = sess.pos;
    let end_pos = start_pos + len;
    if end_pos + 64 >= pool.cfg.max_ctx {
        return Err(format!(
            "stitching {} slice ({len} tok) exceeds Kv256k ctx {} (current {start_pos})",
            cart.header.source_name, pool.cfg.max_ctx
        ));
    }
    if len > eng.max_ctx {
        return Err(format!(
            "slice {} ({len} tok) exceeds transient unpack capacity ({} tok)",
            cart.header.source_name, eng.max_ctx
        ));
    }

    let t0 = Instant::now();
    eng.reserve(len.max(EXT).min(eng.max_ctx), false);

    // 1. Unpack ONLY overlapping pages of `[t_start..t_end)` into transient `eng.kv_full[0..len)`
    let (pages_read, mut disk_bytes_read) =
        cart.mount_full_slice_into_engine(eng, 0, t_start, t_end)?;

    // 2. Append into `Kv256kPool` (handling arbitrary `start_pos % pt` & summarizing completed pages)
    if load_eof_swa_and_cs {
        let swa_win_start = end_pos.saturating_sub(EXT);
        let swa_first = start_pos.max(swa_win_start);
        let swa_nkeys = end_pos - swa_first;
        let swa_loc_start = t_start + (swa_first - start_pos);
        if swa_nkeys > 0 {
            disk_bytes_read +=
                cart.mount_swa_slice_into_engine(eng, start_pos, t_start, swa_loc_start, t_end)?;
        }
        disk_bytes_read += cart.mount_cs_into_engine(eng)?;
        pool.append_fp16_kv_from_engine(sess, 0, len, swa_first, swa_nkeys, true)?;
    } else {
        pool.append_fp16_kv_from_engine(sess, 0, len, 0, 0, false)?;
        if let Some(cs_slot) = sess.cs_slot {
            pool.zero_cs_slots(&[cs_slot]);
        }
    }

    // 3. Immediately release transient dense FP16 scratch!
    eng.shrink_kv();

    Ok(SliceStitchStats {
        stitched_tokens: len,
        pages_read,
        disk_bytes_read,
        loaded_eof_swa_and_cs: load_eof_swa_and_cs,
        stitch_ms: t0.elapsed().as_secs_f64() * 1e3,
        end_pos,
    })
}

pub fn run_kv_pack(eng: &Engine, tk: &Tokenizer, input_path: &str, out_path: &str, kv_bits: u32) -> StateResult<()> {
    let kv_format = kv_bits_to_format(kv_bits);
    let (doc_text, source_name, n_files, raw_text_bytes) = collect_input_document(input_path)?;

    let content_hash = fnv1a_bytes(doc_text.as_bytes());
    // Tokenize source files with `parse_special = false` so literal `<|...|>` in code never hijacks chat framing!
    let file_toks = tk.encode(&doc_text, false);
    drop(doc_text);

    println!(
        "[ikv] Packing {} ({} file{}, {:.1} KiB text -> {} tokens) as {} -> {}",
        input_path,
        n_files,
        if n_files == 1 { "" } else { "s" },
        raw_text_bytes as f64 / 1024.0,
        file_toks.len(),
        kv_fmt_name(kv_format),
        out_path
    );

    match pack_tokens_to_ikv(
        eng,
        tk,
        &file_toks,
        &source_name,
        content_hash,
        out_path,
        kv_format,
    ) {
        Ok(m) => {
            let pf_tps = m.n_tokens as f64 / (m.prefill_ms / 1e3).max(1e-9);
            let compr = m.raw_fp16_bytes as f64 / m.ikv_file_bytes.max(1) as f64;
            println!(
                "[ikv] DONE  : {} tokens | prefill {:.1} ms ({:.0} tok/s) | compress+write {:.1} ms",
                m.n_tokens, m.prefill_ms, pf_tps, m.pack_write_ms
            );
            println!(
                "[ikv] SIZE  : raw FP16 {:.2} MiB -> .ikv {:.2} MiB ({:.2}x smaller) | hash 0x{:016x}",
                m.raw_fp16_bytes as f64 / 1048576.0,
                m.ikv_file_bytes as f64 / 1048576.0,
                compr,
                m.content_hash
            );
            println!(
                "[ikv] LAYOUT: FullKV {:.2} MiB + SWA tail {:.2} MiB + Sketches {:.2} MiB + CS {:.2} MiB (4 KiB aligned)",
                m.full_bytes as f64 / 1048576.0,
                m.swa_bytes as f64 / 1048576.0,
                m.sketch_bytes as f64 / 1048576.0,
                m.cs_bytes as f64 / 1048576.0
            );
        }
        Err(error) => return Err(format!("pack failed: {error}").into()),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_kv_read(
    eng: &Engine,
    tk: &Tokenizer,
    ikv_paths: &[String],
    system_prompt: &str,
    question: &str,
    max_new: usize,
    recompute_seam: usize,
    temp: f32,
) -> StateResult<()> {
    if eng.kv8 || eng.tier_on() {
        return Err("cartridge read requires exact FP16 in-memory KV cache".into());
    }
    let t_open = Instant::now();
    let mut cartridges = Vec::with_capacity(ikv_paths.len());
    for path in ikv_paths {
        let cartridge = MountedIkv::open(path)?;
        cartridge.validate_for_engine(eng)?;
        cartridges.push(cartridge);
    }
    let open_ms = t_open.elapsed().as_secs_f64() * 1e3;

    // Build canonical Inkling system prompt opening the user turn for stitched files
    let sys_text = if system_prompt.contains("<|message_system|>") {
        if system_prompt.contains("<|message_user|>") {
            system_prompt.to_string()
        } else {
            format!("{system_prompt}<|message_user|><|content_text|>")
        }
    } else if !system_prompt.is_empty() {
        format!(
            "<|message_system|><|content_text|>{system_prompt}<|end_message|>\
             <|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>\
             <|message_user|><|content_text|>"
        )
    } else {
        "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>\
         <|message_user|><|content_text|>"
            .to_string()
    };
    let q_text = if question.contains("<|end_message|>") {
        question.to_string()
    } else {
        format!("\n{question}<|end_message|>")
    };

    let sys_toks = tk.encode(&sys_text, true);
    let q_toks = tk.encode(&q_text, true);
    let mounted_toks: usize = cartridges.iter().map(|c| c.n_tokens()).sum();
    let total_prompt = sys_toks.len() + mounted_toks + q_toks.len();
    if total_prompt + 4 >= eng.max_ctx {
        return Err(format!(
            "stitched context ({total_prompt} tok) + generation exceeds max_ctx={}; use --ctx {}",
            eng.max_ctx,
            (total_prompt + max_new + 64).div_ceil(64) * 64
        ).into());
    }

    let reserve_len = (total_prompt + max_new + 16).min(eng.max_ctx);
    eng.reset();
    eng.reserve(reserve_len, false);

    // 1. Prefill ONLY the short system prompt
    let t_sys = Instant::now();
    prefill_chunks(eng, &sys_toks, 0, false);
    let sys_ms = t_sys.elapsed().as_secs_f64() * 1e3;

    // 2. Mount & stitch all `.ikv` cartridges directly into Engine KV cache
    let st = stitch_mounted_ikvs(eng, &cartridges, sys_toks.len(), recompute_seam)
        .map_err(|error| format!("stitch failed: {error}"))?;

    // 3. Prefill ONLY the short question suffix via Session::resume
    let mut sess = Session::resume(eng, tk, st.end_pos);
    let t_q = Instant::now();
    let first = sess.prefill(&q_toks);
    let q_ms = t_q.elapsed().as_secs_f64() * 1e3;

    let total_ttft_ms = open_ms + sys_ms + st.mount_decode_ms + st.seam_ms + q_ms;
    let total_disk_mib: f64 = cartridges.iter().map(|c| c.file_bytes as f64).sum::<f64>() / 1048576.0;
    let read_mib = st.disk_bytes_read as f64 / 1048576.0;

    // 4. Stream generated answer live to stdout
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42);
    let mut sampler = Sampler::new(temp, 64, 0.95, eng.softcap, seed);
    let mut out = std::io::stdout();
    let mut renderer = Renderer::new(true, false);
    let max_gen = max_new.min(sess.ctx_left().saturating_sub(2));
    if max_gen > 0 {
        sess.generate(first, max_gen, &mut sampler, |t| {
            renderer.push(tk, t, &mut out);
            true
        });
    }
    renderer.end(&mut out);

    // 5. Timing & speedup summary
    let gen_toks = sess.stats.gen_tokens;
    let gen_tps = gen_toks as f64 / sess.stats.gen_time.as_secs_f64().max(1e-9);
    let mount_eff_tps = st.mounted_tokens as f64 / ((open_ms + st.mount_decode_ms) / 1e3).max(1e-9);
    // Conservative full-prefill baseline on Apple Silicon (~1100 tok/s for Inkling 2 Mini)
    let est_full_pf_ms = (total_prompt as f64 / 1100.0) * 1e3;
    let est_speedup = est_full_pf_ms / total_ttft_ms.max(0.05);

    eprintln!(
        "\n[ikv-read] Mounted {} cartridge{} ({} tok, {:.1} MiB on disk, {:.1} MiB read, {} SWA skipped, seam={})",
        cartridges.len(),
        if cartridges.len() == 1 { "" } else { "s" },
        st.mounted_tokens,
        total_disk_mib,
        read_mib,
        st.swa_files_skipped,
        recompute_seam
    );
    eprintln!(
        "[ikv-read] TTFT breakdown: open {:.1} ms | sys ({} tok) {:.1} ms | mount+decode {:.1} ms ({:.0} eff tok/s) | seam {:.1} ms | question ({} tok) {:.1} ms",
        open_ms,
        sys_toks.len(),
        sys_ms,
        st.mount_decode_ms,
        mount_eff_tps,
        st.seam_ms,
        q_toks.len(),
        q_ms
    );
    eprintln!(
        "[ikv-read] TOTAL TTFT: {:.1} ms vs ~{:.0} ms est. full prefill ({:.1}x instant-read speedup) | decode {} tok @ {:.1} tok/s",
        total_ttft_ms, est_full_pf_ms, est_speedup, gen_toks, gen_tps
    );
    Ok(())
}

fn load_source_snippet(rel: &str, fallback_tag: &str) -> String {
    let candidates = [
        format!("src/{rel}"),
        format!("../inkling-engine/src/{rel}"),
        format!("/Users/eris/Documents/Programming/Projects/inkling-engine/src/{rel}"),
    ];
    for c in &candidates {
        if let Ok(s) = std::fs::read_to_string(c) {
            return s;
        }
    }
    // Self-contained deterministic Rust fallback if executed outside repository root
    let mut s = String::new();
    for i in 0..90 {
        s.push_str(&format!(
            "pub fn {fallback_tag}_worker_{i}(slot: usize, page: u64, stride: usize) -> u64 {{\n\
             \tlet base = (slot as u64).wrapping_mul(0x9E37_79B9) ^ page.rotate_left({r});\n\
             \tbase.wrapping_add((stride * {m}) as u64) & 0xFFFF_FFFF\n\
             }}\n\n",
            r = (i % 29) + 1,
            m = i * 17 + 31
        ));
    }
    s
}

fn build_realistic_test_file(
    tk: &Tokenizer,
    filename: &str,
    raw_src: &str,
    needle_block: &str,
    target_toks: usize,
) -> (String, Vec<u32>) {
    let lines: Vec<&str> = raw_src.lines().collect();
    let mut body_before = String::new();
    let mut body_after = String::new();
    let half_target = target_toks / 2;

    let mut idx = 0usize;
    let mut cur_toks = 0usize;
    while cur_toks < half_target && !lines.is_empty() {
        let end = (idx + 12).min(lines.len());
        let chunk = lines[idx..end].join("\n") + "\n";
        cur_toks += tk.encode(&chunk, false).len();
        body_before.push_str(&chunk);
        idx = if end >= lines.len() { 0 } else { end };
    }
    cur_toks = 0;
    while cur_toks < half_target && !lines.is_empty() {
        let end = (idx + 12).min(lines.len());
        let chunk = lines[idx..end].join("\n") + "\n";
        cur_toks += tk.encode(&chunk, false).len();
        body_after.push_str(&chunk);
        idx = if end >= lines.len() { 0 } else { end };
    }

    let doc = format!(
        "// === FILE: {filename} ===\n{body_before}\n{needle_block}\n{body_after}\n"
    );
    let toks = tk.encode(&doc, false);
    (doc, toks)
}

fn decode_tokens_string(tk: &Tokenizer, toks: &[u32]) -> String {
    let bytes: Vec<u8> = toks
        .iter()
        .flat_map(|&t| tk.decode_bytes(t).iter().copied())
        .collect();
    String::from_utf8_lossy(&bytes).to_string()
}

#[allow(clippy::too_many_arguments)]
fn eval_stitched_against_gt(
    eng: &Engine,
    tk: &Tokenizer,
    q_start: usize,
    q_toks: &[u32],
    gt_toks: &[u32],
    gt_logits: &[Vec<f32>],
    d: usize,
    gen_len: usize,
) -> (f64, f64, usize, f64, String) {
    let t_q = Instant::now();
    prefill_chunks(eng, q_toks, q_start, true);
    let q_ms = t_q.elapsed().as_secs_f64() * 1e3;

    // Snapshot post-question state so we can run BOTH teacher-forced KL AND free-running greedy generation!
    let snap = eng.snapshot();
    let first_logits_raw = eng.logits().to_vec();

    // 1. Teacher-forced KL & argmax across `d` steps
    let mut sum_kl = 0.0f64;
    let mut worst_kl = 0.0f64;
    let mut agree = 0usize;
    for step in 0..d {
        let lg: Vec<f32> = if step == 0 {
            first_logits_raw
                .iter()
                .map(|&x| softcap(x, eng.softcap))
                .collect()
        } else {
            let pos = q_start + q_toks.len() + step - 1;
            eng.set_tokens(pos, &[gt_toks[step - 1]]);
            let cb = eng.gpu.cmd();
            eng.encode_step(&cb, pos, true, false);
            cb.commit();
            cb.waitUntilCompleted();
            eng.logits().iter().map(|&x| softcap(x, eng.softcap)).collect()
        };
        let kl = kl_div(&gt_logits[step], &lg);
        if argmax(&lg) == argmax(&gt_logits[step]) {
            agree += 1;
        }
        sum_kl += kl;
        if kl > worst_kl {
            worst_kl = kl;
        }
    }

    // 2. Free-running greedy decode to test real end-to-end needle recall!
    eng.restore(&snap);
    let mut gen_toks = Vec::with_capacity(gen_len);
    let mut cur_tok = argmax(&first_logits_raw) as u32;
    gen_toks.push(cur_tok);
    for step in 1..gen_len {
        if cur_tok == tk.eos {
            break;
        }
        let pos = q_start + q_toks.len() + step - 1;
        eng.set_tokens(pos, &[cur_tok]);
        let cb = eng.gpu.cmd();
        eng.encode_step(&cb, pos, true, false);
        cb.commit();
        cb.waitUntilCompleted();
        cur_tok = argmax(eng.logits()) as u32;
        gen_toks.push(cur_tok);
    }
    let gen_text = decode_tokens_string(tk, &gen_toks);

    (sum_kl / d as f64, worst_kl, agree, q_ms, gen_text)
}

pub fn run_kv_pack_check(eng: &Engine, tk: &Tokenizer, decode_steps: usize) {
    if eng.kv8 || eng.tier_on() {
        eprintln!("[ikv-check] error: requires exact FP16 in-memory KV cache (disable --kv8 and --kv-disk)");
        return;
    }

    let d = decode_steps.clamp(8, 96);
    let gen_len = d.max(64);
    let pid = std::process::id();
    let mut tmp = TempFileGuard::new();

    println!("==========================================================================================");
    println!("  INKLING-2-MINI `.ikv` PRE-PROCESSED KV CARTRIDGES & INSTANT MULTI-FILE STITCHING CHECK");
    println!("==========================================================================================");

    // -------------------------------------------------------------------------
    // PART 0: 1-File Bit-Exact FP16 Roundtrip Verification
    // -------------------------------------------------------------------------
    println!("\n[PART 0] 1-File Standalone FP16 Roundtrip Parity Check (must be KL = 0.000000, bit-exact):");
    let rt_src = load_source_snippet("sampler.rs", "rt_sampler");
    let (_, rt_file_toks) = build_realistic_test_file(
        tk,
        "roundtrip_test.rs",
        &rt_src,
        "pub const ROUNDTRIP_MAGIC: u64 = 0xCAFE_BEEF_1337;",
        640,
    );
    let rt_q_toks = tk.encode(
        "\n// What is the exact hexadecimal value of ROUNDTRIP_MAGIC?\n// Answer: 0x",
        false,
    );
    let rt_d = d.min(16);
    let rt_path = tmp.track(format!("/tmp/inkling_ikv_test_{pid}_rt1_fp16.ikv"));
    let rt_pack = match pack_tokens_with_prefix(
        eng,
        &[],
        &rt_file_toks,
        "roundtrip_test.rs",
        fnv1a_bytes(b"roundtrip_test.rs"),
        &rt_path,
        KV_FMT_FP16,
    ) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("[ikv-check] roundtrip pack failed: {e}");
            return;
        }
    };

    // Ground truth for 1-file roundtrip
    let rt_total = rt_file_toks.len() + rt_q_toks.len() + rt_d + 8;
    let prev_tail = eng.tail.get();
    eng.tail.set(false);
    eng.reset();
    eng.reserve(rt_total, false);
    prefill_chunks(eng, &rt_file_toks, 0, false);
    prefill_chunks(eng, &rt_q_toks, rt_file_toks.len(), true);
    let mut rt_gt_toks = Vec::with_capacity(rt_d);
    let mut rt_gt_raw = Vec::with_capacity(rt_d);
    let mut rt_gt_sc = Vec::with_capacity(rt_d);
    for step in 0..rt_d {
        if step > 0 {
            let pos = rt_file_toks.len() + rt_q_toks.len() + step - 1;
            eng.set_tokens(pos, &[rt_gt_toks[step - 1]]);
            let cb = eng.gpu.cmd();
            eng.encode_step(&cb, pos, true, false);
            cb.commit();
            cb.waitUntilCompleted();
        }
        let raw = eng.logits().to_vec();
        let sc: Vec<f32> = raw.iter().map(|&x| softcap(x, eng.softcap)).collect();
        rt_gt_toks.push(argmax(&sc) as u32);
        rt_gt_raw.push(raw);
        rt_gt_sc.push(sc);
    }

    // Load 1-file FP16 cartridge into a fresh engine and verify bit-exact logits!
    let rt_cart = MountedIkv::open(&rt_path).expect("open rt1.ikv");
    eng.reset();
    eng.reserve(rt_total, false);
    let _ = stitch_mounted_ikvs(eng, &[rt_cart], 0, 0).expect("stitch rt1");
    prefill_chunks(eng, &rt_q_toks, rt_file_toks.len(), true);
    let mut rt_sum_kl = 0.0f64;
    let mut rt_worst_kl = 0.0f64;
    let mut rt_max_diff = 0.0f32;
    let mut rt_agree = 0usize;
    let mut rt_bit_exact = 0usize;
    for step in 0..rt_d {
        if step > 0 {
            let pos = rt_file_toks.len() + rt_q_toks.len() + step - 1;
            eng.set_tokens(pos, &[rt_gt_toks[step - 1]]);
            let cb = eng.gpu.cmd();
            eng.encode_step(&cb, pos, true, false);
            cb.commit();
            cb.waitUntilCompleted();
        }
        let raw = eng.logits();
        let sc: Vec<f32> = raw.iter().map(|&x| softcap(x, eng.softcap)).collect();
        let kl = kl_div(&rt_gt_sc[step], &sc);
        rt_sum_kl += kl;
        rt_worst_kl = rt_worst_kl.max(kl);
        if argmax(&sc) == argmax(&rt_gt_sc[step]) {
            rt_agree += 1;
        }
        let mut step_exact = true;
        for (&a, &b) in raw.iter().zip(&rt_gt_raw[step]) {
            let df = (a - b).abs();
            if df > rt_max_diff {
                rt_max_diff = df;
            }
            if a.to_bits() != b.to_bits() {
                step_exact = false;
            }
        }
        if step_exact {
            rt_bit_exact += 1;
        }
    }
    eng.tail.set(prev_tail);
    println!(
        "  1-File FP16 roundtrip ({} tok, {:.1} MiB): mean KL = {:.6} | worst KL = {:.6} | max |dlogit| = {:.2e} | argmax {}/{} | bit-exact {}/{} [{}]",
        rt_pack.n_tokens,
        rt_pack.ikv_file_bytes as f64 / 1048576.0,
        rt_sum_kl / rt_d as f64,
        rt_worst_kl,
        rt_max_diff,
        rt_agree,
        rt_d,
        rt_bit_exact,
        rt_d,
        if rt_agree == rt_d && rt_worst_kl < 1e-6 { "PASS" } else { "WARN" }
    );

    // -------------------------------------------------------------------------
    // PART 1: Build 3 Completely Separate Realistic Files with Planted Needles
    // -------------------------------------------------------------------------
    let src1 = load_source_snippet("session.rs", "telemetry");
    let src2 = load_source_snippet("tokenizer.rs", "ledger");
    let src3 = load_source_snippet("engine.rs", "dispatch");

    let needle1 = "\
// ---- Telemetry Router Production Constants (File 1) ----\n\
pub const HELIOS_CANARY_CODENAME: &str = \"OBSIDIAN-FALCON-419\";\n\
pub const PRIMARY_INGEST_PORT: u16 = 28473;\n";

    let needle2 = "\
// ---- Storage Ledger Production Constants (File 2) ----\n\
pub const SHARD_QUORUM_TOKEN: &str = \"QUARTZ-MEADOW-772\";\n\
pub const EVICTION_WATERMARK_PCT: u32 = 83;\n";

    let needle3 = "\
// ---- Kernel Dispatch Production Constants (File 3) ----\n\
pub const FALLBACK_KERNEL_TAG: &str = \"k_wht_emerald_906\";\n\
pub const RELEASE_FREEZE_EPOCH: &str = \"2026-11-29T18:45Z\";\n";

    let (doc1, f1_toks) = build_realistic_test_file(tk, "telemetry_router.rs", &src1, needle1, 1450);
    let (doc2, f2_toks) = build_realistic_test_file(tk, "storage_ledger.rs", &src2, needle2, 1450);
    let (doc3, f3_toks) = build_realistic_test_file(tk, "kernel_dispatch.rs", &src3, needle3, 1450);

    let sys_prompt = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>\
        <|message_system|><|content_text|>You are a precise code analysis assistant. \
        Report every requested constant verbatim from the three source files provided.<|end_message|>\
        <|message_user|><|content_text|>";
    let q_prompt = "\nList the exact constant values defined across the three files above:\n\
        1. From telemetry_router.rs: HELIOS_CANARY_CODENAME and PRIMARY_INGEST_PORT\n\
        2. From storage_ledger.rs: SHARD_QUORUM_TOKEN and EVICTION_WATERMARK_PCT\n\
        3. From kernel_dispatch.rs: FALLBACK_KERNEL_TAG and RELEASE_FREEZE_EPOCH\n\
        Reply concisely in 3 numbered lines with exact values.<|end_message|><|message_model|><|content_text|>";

    let sys_toks = tk.encode(sys_prompt, true);
    let q_toks = tk.encode(q_prompt, true);
    let total_files_toks = f1_toks.len() + f2_toks.len() + f3_toks.len();
    let q_start = sys_toks.len() + total_files_toks;
    let total_prompt = q_start + q_toks.len();
    let need_ctx = total_prompt + gen_len + 16;

    if need_ctx > eng.max_ctx {
        eprintln!(
            "[ikv-check] error: test needs {need_ctx} ctx tokens but engine max_ctx={}; run with -c 8192",
            eng.max_ctx
        );
        return;
    }

    println!(
        "\n[PART 1] 3-File Standalone Multi-File Stitching Corpus:\n  \
         sys={} tok | File1(telemetry_router.rs)={} tok | File2(storage_ledger.rs)={} tok | File3(kernel_dispatch.rs)={} tok | Q={} tok\n  \
         Total prompt = {} tok (files = {} tok, decode eval = {} steps, free-gen = {} tok)",
        sys_toks.len(),
        f1_toks.len(),
        f2_toks.len(),
        f3_toks.len(),
        q_toks.len(),
        total_prompt,
        total_files_toks,
        d,
        gen_len
    );

    let files_meta: [(&str, &str, &[u32]); 3] = [
        ("telemetry_router.rs", &doc1, &f1_toks),
        ("storage_ledger.rs", &doc2, &f2_toks),
        ("kernel_dispatch.rs", &doc3, &f3_toks),
    ];

    // Pack all 3 files COMPLETELY STANDALONE (zero knowledge of system prompt or sibling files!)
    let canonical_prefix = canonical_file_prefix(tk);
    let mut pack_set = |tag: &str, kv_fmt: u32, prefix: &[u32]| -> Result<(Vec<String>, u64, u64), String> {
        let mut paths = Vec::with_capacity(3);
        let mut tot_disk = 0u64;
        let mut tot_raw = 0u64;
        for (i, (name, doc, toks)) in files_meta.iter().enumerate() {
            let p = tmp.track(format!("/tmp/inkling_ikv_test_{pid}_{tag}_f{i}.ikv"));
            let m = pack_tokens_with_prefix(
                eng,
                prefix,
                toks,
                name,
                fnv1a_bytes(doc.as_bytes()),
                &p,
                kv_fmt,
            )?;
            tot_disk += m.ikv_file_bytes;
            tot_raw += m.raw_fp16_bytes;
            paths.push(p);
        }
        Ok((paths, tot_disk, tot_raw))
    };

    let (p_sa_fp16, sz_sa_fp16, raw_3files) = pack_set("sa_fp16", KV_FMT_FP16, &[]).expect("pack sa_fp16");
    let (p_sa_k3v2, sz_sa_k3v2, _) = pack_set("sa_k3v2", KV_FMT_WHT_K3V2, &[]).expect("pack sa_k3v2");
    let (p_pc_fp16, sz_pc_fp16, _) = pack_set("pc_fp16", KV_FMT_FP16, &canonical_prefix).expect("pack pc_fp16");
    let (p_pc_k3v2, sz_pc_k3v2, _) = pack_set("pc_k3v2", KV_FMT_WHT_K3V2, &canonical_prefix).expect("pack pc_k3v2");

    // -------------------------------------------------------------------------
    // PART 2: Ground Truth (Full Fresh Prefill of [sys | f1 | f2 | f3 | Q])
    // -------------------------------------------------------------------------
    eng.tail.set(false);
    eng.reset();
    eng.reserve(need_ctx, false);
    eng.ensure_batch(total_prompt.min(eng.chunk));

    let mut full_prompt_toks = Vec::with_capacity(total_prompt);
    full_prompt_toks.extend_from_slice(&sys_toks);
    full_prompt_toks.extend_from_slice(&f1_toks);
    full_prompt_toks.extend_from_slice(&f2_toks);
    full_prompt_toks.extend_from_slice(&f3_toks);
    full_prompt_toks.extend_from_slice(&q_toks);

    let t_gt = Instant::now();
    prefill_chunks(eng, &full_prompt_toks, 0, true);
    let gt_ttft_ms = t_gt.elapsed().as_secs_f64() * 1e3;

    let mut gt_toks = Vec::with_capacity(gen_len);
    let mut gt_logits = Vec::with_capacity(d);
    for step in 0..gen_len {
        if step > 0 {
            let pos = total_prompt + step - 1;
            eng.set_tokens(pos, &[gt_toks[step - 1]]);
            let cb = eng.gpu.cmd();
            eng.encode_step(&cb, pos, true, false);
            cb.commit();
            cb.waitUntilCompleted();
        }
        let sc: Vec<f32> = eng.logits().iter().map(|&x| softcap(x, eng.softcap)).collect();
        let tok = argmax(&sc) as u32;
        gt_toks.push(tok);
        if step < d {
            gt_logits.push(sc);
        }
    }
    let gt_text = decode_tokens_string(tk, &gt_toks);

    // Quick sketch top-K page retrieval sanity test on one WHT_K3V2 cartridge
    {
        let probe_cart = MountedIkv::open(&p_pc_k3v2[0]).expect("open sketch probe");
        let q_test = [0.088f32; HD];
        let top4 = probe_cart.score_pages_for_query(0, 0, &q_test, 4);
        let mut pbuf = vec![0u8; probe_cart.full_page_bytes()];
        probe_cart.read_full_page(top4[0].0, &mut pbuf).expect("demand pread top page");
        println!(
            "  Demand-page F_NOCACHE pread check: {} pages indexed ({:.1} KiB sketches), top-1 page={} ({:.1} KiB page)",
            probe_cart.header.n_pages(),
            probe_cart.header.page_sketch_len as f64 / 1024.0,
            top4[0].0,
            pbuf.len() as f64 / 1024.0
        );
    }

    let check_needles = |text: &str| -> (usize, usize) {
        let f1_ok = text.contains("OBSIDIAN-FALCON-419");
        let f2_ok = text.contains("QUARTZ-MEADOW-772");
        let f3_ok = text.contains("k_wht_emerald_906");
        let files_hit = (f1_ok as usize) + (f2_ok as usize) + (f3_ok as usize);
        let facts_hit = files_hit
            + (text.contains("28473") as usize)
            + (text.contains("83") as usize)
            + (text.contains("2026-11-29T18:45Z") as usize);
        (files_hit, facts_hit)
    };
    let snippet = |text: &str| -> String {
        let clean: String = text
            .chars()
            .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
            .collect();
        let trimmed = clean.trim();
        let mut chars = trimmed.chars();
        let head: String = chars.by_ref().take(71).collect();
        if chars.next().is_some() {
            format!("{head}...")
        } else {
            head
        }
    };

    // -------------------------------------------------------------------------
    // PART 3: Evaluate All Instant-Mount Modes vs Ground Truth
    // -------------------------------------------------------------------------
    let modes: [(&str, &[String], u64, usize); 7] = [
        ("1. FP16 Standalone  (seam= 0)", &p_sa_fp16, sz_sa_fp16, 0),
        ("2. FP16 Standalone  (seam=16)", &p_sa_fp16, sz_sa_fp16, 16),
        ("3. K3V2 Standalone  (seam= 0)", &p_sa_k3v2, sz_sa_k3v2, 0),
        ("4. K3V2 Standalone  (seam=16)", &p_sa_k3v2, sz_sa_k3v2, 16),
        ("5. FP16 Prefix-Cond (seam= 0)", &p_pc_fp16, sz_pc_fp16, 0),
        ("6. K3V2 Prefix-Cond (seam= 0)", &p_pc_k3v2, sz_pc_k3v2, 0),
        ("7. K3V2 Prefix-Cond (seam=16)", &p_pc_k3v2, sz_pc_k3v2, 16),
    ];

    println!("\n[PART 2] Multi-File `.ikv` Instant-Mount Benchmark vs Full Fresh Prefill:");
    println!(
        "  {:<30} | {:>8} | {:>9} {:>7} | {:>8} {:>8} | {:>6} | {:>7}",
        "Mode", "Disk MiB", "TTFT ms", "Speedup", "Mean KL", "Worst KL", "Argmax", "Needles"
    );
    println!("  {}", "-".repeat(104));

    let (gt_files, gt_facts) = check_needles(&gt_text);
    println!(
        "  {:<30} | {:>6.1} M | {:>7.1} ms {:>6.2}x | {:>8.5} {:>8.5} | {:>2}/{:<3} | {}/3 ({}/6)",
        "0. Ground Truth (Full Prefill)",
        raw_3files as f64 / 1048576.0,
        gt_ttft_ms,
        1.0,
        0.0,
        0.0,
        d,
        d,
        gt_files,
        gt_facts
    );

    let mut snippets: Vec<(String, String)> = vec![("Ground Truth".into(), snippet(&gt_text))];

    for &(label, paths, disk_bytes, seam) in &modes {
        eng.reset();
        eng.reserve(need_ctx, false);

        let t_open = Instant::now();
        let carts: Vec<MountedIkv> = paths
            .iter()
            .map(|p| MountedIkv::open(p).expect("open test cartridge"))
            .collect();
        let open_ms = t_open.elapsed().as_secs_f64() * 1e3;

        let t_sys = Instant::now();
        prefill_chunks(eng, &sys_toks, 0, false);
        let sys_ms = t_sys.elapsed().as_secs_f64() * 1e3;

        let st = stitch_mounted_ikvs(eng, &carts, sys_toks.len(), seam).expect("stitch test");
        let (mean_kl, worst_kl, agree, q_ms, gen_text) =
            eval_stitched_against_gt(eng, tk, q_start, &q_toks, &gt_toks, &gt_logits, d, gen_len);

        let ttft_ms = open_ms + sys_ms + st.mount_decode_ms + st.seam_ms + q_ms;
        let speedup = gt_ttft_ms / ttft_ms.max(0.05);
        let (nf_hit, nfact_hit) = check_needles(&gen_text);

        println!(
            "  {:<30} | {:>6.1} M | {:>7.1} ms {:>6.2}x | {:>8.5} {:>8.5} | {:>2}/{:<3} | {}/3 ({}/6)",
            label,
            disk_bytes as f64 / 1048576.0,
            ttft_ms,
            speedup,
            mean_kl,
            worst_kl,
            agree,
            d,
            nf_hit,
            nfact_hit
        );
        snippets.push((label.to_string(), snippet(&gen_text)));
    }

    println!("\n  Generated answer snippets (actual free-running greedy decode):");
    for (lbl, sn) in &snippets {
        println!("    {:<30}: {sn}", lbl);
    }

    // -------------------------------------------------------------------------
    // PART 4: Exact 256K Archive Footprint & Mount Projection
    // -------------------------------------------------------------------------
    let ctx_256k = 262_144usize;
    let pages_256k = ctx_256k / IKV_PAGE_TOKS;
    let sk_256k_mib = (pages_256k * IKV_N_FULL * NKV * IKV_PAGE_SKETCH_BYTES) as f64 / 1048576.0;
    let tok_256k_mib = (ctx_256k * 4) as f64 / 1048576.0;
    let cs_fp16_mib = (N_SLOT * NCH * 3 * 2) as f64 / 1048576.0;
    let cs_fp32_mib = (N_SLOT * NCH * 3 * 4) as f64 / 1048576.0;

    let fp16_full_gib = (pages_256k * full_page_stride_bytes(KV_FMT_FP16, IKV_N_FULL, NKV, IKV_PAGE_TOKS)) as f64 / (1u64 << 30) as f64;
    let fp16_swa_mib = (IKV_N_SWA * NKV * EXT * 512) as f64 / 1048576.0;
    let kv4_full_gib = (pages_256k * full_page_stride_bytes(KV_FMT_WHT_KV4, IKV_N_FULL, NKV, IKV_PAGE_TOKS)) as f64 / (1u64 << 30) as f64;
    let kv4_swa_mib = (IKV_N_SWA * NKV * (HD * 2 + EXT * 132)) as f64 / 1048576.0;
    let k3v2_full_gib = (pages_256k * full_page_stride_bytes(KV_FMT_WHT_K3V2, IKV_N_FULL, NKV, IKV_PAGE_TOKS)) as f64 / (1u64 << 30) as f64;
    let k3v2_swa_mib = (IKV_N_SWA * NKV * (HD * 2 + 768 * 68 + 256 * 132)) as f64 / 1048576.0;

    println!("\n[PART 3] Exact 256K-Token (262,144 tok) `.ikv` Archive & Demand-Mount Footprint:");
    println!(
        "  {:<12} | {:>10} | {:>10} | {:>10} | {:>11} | {:>8}",
        "Format", "Full Pages", "SWA Tail", "Sketches", "Total Disk", "RAM Mount"
    );
    println!("  {}", "-".repeat(78));
    println!(
        "  {:<12} | {:>7.2} GiB | {:>7.1} MiB | {:>7.1} MiB | {:>8.2} GiB | {:>6.1} MiB",
        "FP16",
        fp16_full_gib,
        fp16_swa_mib,
        sk_256k_mib,
        fp16_full_gib + (fp16_swa_mib + sk_256k_mib + cs_fp32_mib + tok_256k_mib) / 1024.0,
        sk_256k_mib + fp16_swa_mib + cs_fp32_mib
    );
    println!(
        "  {:<12} | {:>7.2} GiB | {:>7.1} MiB | {:>7.1} MiB | {:>8.2} GiB | {:>6.1} MiB",
        "WHT_KV4",
        kv4_full_gib,
        kv4_swa_mib,
        sk_256k_mib,
        kv4_full_gib + (kv4_swa_mib + sk_256k_mib + cs_fp16_mib + tok_256k_mib) / 1024.0,
        sk_256k_mib + kv4_swa_mib + cs_fp16_mib
    );
    println!(
        "  {:<12} | {:>7.2} GiB | {:>7.1} MiB | {:>7.1} MiB | {:>8.2} GiB | {:>6.1} MiB",
        "WHT_K3V2",
        k3v2_full_gib,
        k3v2_swa_mib,
        sk_256k_mib,
        k3v2_full_gib + (k3v2_swa_mib + sk_256k_mib + cs_fp16_mib + tok_256k_mib) / 1024.0,
        sk_256k_mib + k3v2_swa_mib + cs_fp16_mib
    );

    eng.release_batch();
    eng.tail.set(prev_tail);
    println!("\n[ikv-check] All temporary /tmp/inkling_ikv_test_*.ikv files cleaned up.");
}

