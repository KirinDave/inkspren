//! Dense FP16 cartridge boundary. Rows are chronological and independent of the device pitch.
use super::{
    cache::Encoding,
    driver,
    model::{EXT, HD, NCH, NKV, N_SLOT},
    reload, Engine, Profile, Sampler, Session, SessionKind, Stats,
};
use inkspren_core::{
    guidance::Guidance, runtime::InferenceSession, DrafterChoice, Tokenizer,
};
use crate::{CartridgeGpuError, Result};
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
    allow_sparse: bool,
}

impl Native {
    pub fn open(
        path: &str,
        registered_iq3: bool,
        cap: Option<usize>,
        guidance: Guidance,
        drafter: DrafterChoice,
    ) -> Result<Self> {
        Self::open_with_mode(path, registered_iq3, cap, guidance, drafter, false)
    }

    pub fn open_with_mode(
        path: &str,
        registered_iq3: bool,
        cap: Option<usize>,
        guidance: Guidance,
        drafter: DrafterChoice,
        kv8_auto_sparse: bool,
    ) -> Result<Self> {
        let encoding = if kv8_auto_sparse {
            Encoding::Kv8
        } else {
            Encoding::Fp16
        };
        #[allow(unused_mut)]
        let mut engine = Engine::load_encoded(
            path,
            cap,
            driver::device_ordinal()?,
            SessionKind::Command,
            guidance,
            Profile::Fast,
            reload::Placement::Untracked,
            encoding,
        )?;
        if engine.guidance() != guidance || !engine.prefill.is_fast() {
            return Err(CartridgeGpuError::GuidanceOrProfileMismatch.into());
        }
        if engine.model.uses_packed_iq() && !engine.device.uses_native_iq3_prefill() {
            return Err(CartridgeGpuError::RequiresNativeExperts.into());
        }
        #[cfg(feature = "rocm")]
        if kv8_auto_sparse && engine.model.uses_packed_iq() {
            engine.pager_policy.auto_sparse = true;
        }
        #[cfg(all(feature = "rocm", feature = "iq3"))]
        engine.configure_cartridge_drafter(std::path::Path::new(path), registered_iq3, drafter)?;
        #[cfg(not(all(feature = "rocm", feature = "iq3")))]
        let _ = (registered_iq3, drafter);
        Ok(Self {
            engine,
            position: 0,
            allow_sparse: kv8_auto_sparse,
        })
    }

    pub fn kv_mode_label(&self) -> &'static str {
        if self.allow_sparse {
            "kv8+sparse-kv4"
        } else {
            "fp16"
        }
    }

    pub fn enable_loop_escape(&mut self) -> Result<()> {
        self.engine.attach_patches("run", &[], false, 2, false, None)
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
        if self.allow_sparse {
            return self.engine.reserve_token_tape(end);
        }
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
            let [swa_cap, full_cap] = self.engine.cache.capacities_now();
            return Err(CartridgeGpuError::DenseCacheInsufficient {
                requested: end,
                swa_cap,
                full_cap,
            }
            .into());
        }
        self.engine.reserve_token_tape(end)
    }

    pub fn splice_cartridge(
        &mut self,
        cart: &inkspren_core::ikv::MountedIkv,
        ids: &[u32],
        src: Range<usize>,
        is_eof: bool,
    ) -> Result<&'static str> {
        let end = self
            .position
            .checked_add(ids.len())
            .ok_or(CartridgeGpuError::PositionOverflow)?;
        self.engine.check_position(end)?;
        let mode = self
            .engine
            .splice_cartridge_range(cart, ids, src, self.position, is_eof)?
            .ok_or(CartridgeGpuError::InvalidKvGeometry)?;
        self.position = end;
        Ok(mode)
    }

    pub fn prefill(&mut self, ids: &[u32]) -> Result<u32> {
        if ids.is_empty() || ids.iter().any(|&t| t as usize >= self.vocab()) {
            return Err(CartridgeGpuError::InvalidPrefillIds.into());
        }
        let end = self
            .position
            .checked_add(ids.len())
            .ok_or(CartridgeGpuError::PositionOverflow)?;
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
        on_token: impl FnMut(u32),
    ) -> Result<bool> {
        self.generate_sampled(first, max, eos, 0.0, 1, 1.0, 0, on_token)
    }

    /// Runs sampled (or greedy when `temp <= 0.0`) decoding from `first`, with any attached
    /// speculative drafter and loop-escape implants active.
    pub fn generate_sampled(
        &mut self,
        first: u32,
        max: usize,
        eos: u32,
        temp: f32,
        top_k: usize,
        top_p: f32,
        seed: u64,
        mut on_token: impl FnMut(u32),
    ) -> Result<bool> {
        if first as usize >= self.vocab() {
            return Err(CartridgeGpuError::InvalidSelectedToken.into());
        }
        let cap = max.min(self.limit().saturating_sub(self.position));
        if cap == 0 {
            return Ok(false);
        }
        let mut sampler = Sampler::new(temp, top_k, top_p, self.engine.model.softcap, seed);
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
            return Err(CartridgeGpuError::ReadOutsideLiveRows.into());
        }
        let slots: Vec<usize> = (0..N_SLOT)
            .filter(|&s| self.engine.cache.is_full(s) == (family == Family::Full))
            .collect();
        let heads = slots.len() * NKV;
        let row_words = rows.len() * HD;
        let mut out = Planes {
            keys: vec![0; heads * row_words],
            values: vec![0; heads * row_words],
        };
        if rows.is_empty() {
            return Ok(out);
        }
        let dev = &self.engine.device;
        let encoding = self.engine.cache.encoding();
        let vw = encoding.vector_words();
        let src = match family {
            Family::Full => dev.full.buffer(),
            Family::Sliding => dev.swa.buffer(),
        };

        // Read dense or recent-ring rows from `src` into `out` at logical offset `dst_off`.
        let read_dense_slot = |slot_ord: usize,
                               slot: usize,
                               sub_rows: Range<usize>,
                               dst_off: usize,
                               out: &mut Planes|
         -> Result<()> {
            if sub_rows.is_empty() {
                return Ok(());
            }
            let (k_base, v_base, cap) = self.engine.cache.slot(slot);
            let cap = cap as usize;
            let n = sub_rows.len();
            if !encoding.is_kv8() {
                for g in 0..NKV {
                    let head_idx = slot_ord * NKV + g;
                    let kb = k_base as usize + g * cap * HD;
                    let vb = v_base as usize + g * cap * HD;
                    transfer_ranges(sub_rows.clone(), cap, |physical, logical| {
                        let local = head_idx * row_words + (dst_off + logical.start) * HD
                            ..head_idx * row_words + (dst_off + logical.end) * HD;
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
            } else {
                let mut k_tmp = vec![0u16; NKV * n * vw];
                let mut v_tmp = vec![0u16; NKV * n * vw];
                for g in 0..NKV {
                    let kb = k_base as usize + g * cap * vw;
                    let vb = v_base as usize + g * cap * vw;
                    transfer_ranges(sub_rows.clone(), cap, |physical, logical| {
                        let local = g * n * vw + logical.start * vw..g * n * vw + logical.end * vw;
                        let words = physical.start * vw..physical.end * vw;
                        dev.stream.memcpy_dtoh(
                            &src.slice(kb + words.start..kb + words.end),
                            &mut k_tmp[local.clone()],
                        )?;
                        dev.stream.memcpy_dtoh(
                            &src.slice(vb + words.start..vb + words.end),
                            &mut v_tmp[local],
                        )?;
                        Ok(())
                    })?;
                }
                dev.stream.synchronize()?;
                for g in 0..NKV {
                    let head_idx = slot_ord * NKV + g;
                    for r in 0..n {
                        let src_off = (g * n + r) * vw;
                        let dst = head_idx * row_words + (dst_off + r) * HD;
                        decode_kv8_row_to_fp16(
                            &k_tmp[src_off..src_off + vw],
                            &mut out.keys[dst..dst + HD],
                        );
                        decode_kv8_row_to_fp16(
                            &v_tmp[src_off..src_off + vw],
                            &mut out.values[dst..dst + HD],
                        );
                    }
                }
            }
            Ok(())
        };

        if family == Family::Full {
            if let Some(pool) = self.engine.pager.as_ref().and_then(|p| p.wht.as_ref()) {
                const PAGE_ROWS: usize = super::cache::pager::wht::PAGE_ROWS;
                for (slot_ord, &slot) in slots.iter().enumerate() {
                    let visit = &pool.visits[slot];
                    let packed_rows = visit.rows;
                    let packed_start = rows.start;
                    let packed_end = rows.end.min(packed_rows);
                    if packed_start < packed_end {
                        let first_page = packed_start / PAGE_ROWS;
                        let last_page = (packed_end - 1) / PAGE_ROWS;
                        for p in first_page..=last_page {
                            let page_words = match &visit.pages[p] {
                                super::cache::pager::wht::Page::Device(owner) => {
                                    let w = dev.stream.clone_dtoh(owner.buffer())?;
                                    dev.stream.synchronize()?;
                                    w
                                }
                                super::cache::pager::wht::Page::Backed(loc) => {
                                    pool.cold.read_page(*loc)?
                                }
                            };
                            let r0 = (p * PAGE_ROWS).max(packed_start);
                            let r1 = ((p + 1) * PAGE_ROWS).min(packed_end);
                            decode_wht_kv4_page_rows(
                                &page_words,
                                slot as u32,
                                (r0 - p * PAGE_ROWS)..(r1 - p * PAGE_ROWS),
                                slot_ord,
                                r0 - rows.start,
                                row_words,
                                &mut out,
                            );
                        }
                    }
                    let recent_start = rows.start.max(packed_rows);
                    let recent_end = rows.end;
                    if recent_start < recent_end {
                        read_dense_slot(
                            slot_ord,
                            slot,
                            recent_start..recent_end,
                            recent_start - rows.start,
                            &mut out,
                        )?;
                    }
                }
                return Ok(out);
            }
        }

        for (slot_ord, &slot) in slots.iter().enumerate() {
            read_dense_slot(slot_ord, slot, rows.clone(), 0, &mut out)?;
        }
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
            return Err(CartridgeGpuError::InvalidMountedIds.into());
        }
        let start = self.position;
        let end = start
            .checked_add(ids.len())
            .ok_or(CartridgeGpuError::PositionOverflow)?;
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
                    return Err(CartridgeGpuError::EofTailMismatch.into());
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
            return Err(CartridgeGpuError::InvalidKvGeometry.into());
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

/// Exact Rust port of `crates/inkspren-gpu/src/kernels/kv8.h` (`ink_kv8::scale`).
#[inline]
fn kv8_scale(code: u32) -> f32 {
    let bits = (((code >> 3) + 110) << 23) | ((code & 7) << 20);
    f32::from_bits(bits)
}

/// Exact Rust port of `crates/inkspren-gpu/src/kernels/kv8.h` (`ink_kv8::scale_code`).
#[inline]
fn kv8_scale_code(maximum: f32) -> u32 {
    if !(maximum > 0.0) {
        return 0;
    }
    let need = maximum * (1.0f32 / 126.0f32);
    let u = need.to_bits();
    let mut code = ((u >> 20) & 0x7FF) as i32 - (110 << 3);
    if (u & 0xF_FFFF) != 0 {
        code += 1;
    }
    code = code.clamp(0, 255);
    if code > 0 && !(kv8_scale((code - 1) as u32) * 126.0 < maximum) {
        code -= 1;
    } else if code < 255 && kv8_scale(code as u32) * 126.0 < maximum {
        code += 1;
    }
    code as u32
}

/// Exact Rust port of `crates/inkspren-gpu/src/kernels/kv8.h` (`ink_kv8::quant`).
#[inline]
fn kv8_quant(value: f32, s: f32, code: u32, lane: usize) -> i8 {
    let bit = if lane < 8 {
        ((code >> (7 - lane)) & 1) as i32
    } else {
        0
    };
    let limit = if lane < 8 && bit == 0 {
        126.0f32
    } else {
        127.0f32
    };
    let y = (value / s).clamp(-limit, limit);
    let q = if lane < 8 {
        2.0 * ((y - bit as f32) * 0.5).round_ties_even() + bit as f32
    } else {
        y.round_ties_even()
    };
    q.clamp(-limit, limit) as i8
}

/// Encode `rows` FP16 vectors (`[row][HD]`) into `KV8` packed `u16` words (`[row][HD/2]`).
fn encode_fp16_rows_to_kv8_serial(src: &[u16], dst: &mut [u16]) {
    debug_assert_eq!(src.len() % HD, 0);
    debug_assert_eq!(dst.len(), src.len() / 2);
    let lut = inkspren_core::ikv::h2f_lut();
    let mut vals = [0.0f32; HD];
    let mut qbytes = [0u8; HD];
    for (s_row, d_row) in src.chunks_exact(HD).zip(dst.chunks_exact_mut(HD / 2)) {
        let mut max_abs = 0.0f32;
        for (i, &h) in s_row.iter().enumerate() {
            let v = lut[h as usize];
            vals[i] = v;
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let code = kv8_scale_code(max_abs);
        let s = kv8_scale(code);
        for i in 0..HD {
            qbytes[i] = kv8_quant(vals[i], s, code, i) as u8;
        }
        for j in 0..(HD / 2) {
            d_row[j] = u16::from_le_bytes([qbytes[2 * j], qbytes[2 * j + 1]]);
        }
    }
}

/// Parallel FP16 -> KV8 row encoder across CPU cores for large cartridge batches.
pub(crate) fn encode_fp16_rows_to_kv8(src: &[u16], dst: &mut [u16]) {
    debug_assert_eq!(src.len() % HD, 0);
    debug_assert_eq!(dst.len(), src.len() / 2);
    let total_rows = src.len() / HD;
    if total_rows < 256 {
        encode_fp16_rows_to_kv8_serial(src, dst);
        return;
    }
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(16)
        .min(total_rows / 64)
        .max(1);
    if threads <= 1 {
        encode_fp16_rows_to_kv8_serial(src, dst);
        return;
    }
    let rows_per = total_rows.div_ceil(threads);
    std::thread::scope(|sc| {
        for (s_chunk, d_chunk) in src
            .chunks(rows_per * HD)
            .zip(dst.chunks_mut(rows_per * (HD / 2)))
        {
            sc.spawn(move || encode_fp16_rows_to_kv8_serial(s_chunk, d_chunk));
        }
    });
}

#[cfg(feature = "cartridge")]
fn decode_kv8_row_to_fp16(src: &[u16], dst: &mut [u16]) {
    debug_assert_eq!(src.len(), HD / 2);
    debug_assert_eq!(dst.len(), HD);
    let mut bytes = [0u8; HD];
    for (i, &w) in src.iter().enumerate() {
        let le = w.to_le_bytes();
        bytes[2 * i] = le[0];
        bytes[2 * i + 1] = le[1];
    }
    let code = (u32::from(bytes[0] & 1) << 7)
        | (u32::from(bytes[1] & 1) << 6)
        | (u32::from(bytes[2] & 1) << 5)
        | (u32::from(bytes[3] & 1) << 4)
        | (u32::from(bytes[4] & 1) << 3)
        | (u32::from(bytes[5] & 1) << 2)
        | (u32::from(bytes[6] & 1) << 1)
        | u32::from(bytes[7] & 1);
    let scale = kv8_scale(code);
    for lane in 0..HD {
        let val = (bytes[lane] as i8 as f32) * scale;
        dst[lane] = inkspren_core::ikv::f32_to_f16(val);
    }
}

#[cfg(feature = "cartridge")]
#[inline]
fn wht_pool_sign(visit: u32, head: u32, dim: u32) -> f32 {
    let mut h = visit
        .wrapping_mul(2654435761)
        ^ head.wrapping_mul(2246822519)
        ^ dim.wrapping_mul(3266489917);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85ebca6b);
    h ^= h >> 13;
    if (h & 1) != 0 { -1.0 } else { 1.0 }
}

#[cfg(feature = "cartridge")]
#[inline]
fn wht128_inplace(x: &mut [f32; HD]) {
    let mut step = 1usize;
    while step < HD {
        let mut i = 0usize;
        while i < HD {
            for j in 0..step {
                let a = x[i + j];
                let b = x[i + j + step];
                x[i + j] = a + b;
                x[i + j + step] = a - b;
            }
            i += step * 2;
        }
        step <<= 1;
    }
    const INV_SQRT_128: f32 = 0.088_388_35;
    for v in x.iter_mut() {
        *v *= INV_SQRT_128;
    }
}

#[cfg(feature = "cartridge")]
fn decode_wht_kv4_page_rows(
    page_words: &[u16],
    visit: u32,
    local_rows: Range<usize>,
    slot_ord: usize,
    dst_row_off: usize,
    row_words: usize,
    out: &mut Planes,
) {
    const PAGE_ROWS: usize = super::cache::pager::wht::PAGE_ROWS;
    const VECS_PER_PLANE: usize = NKV * PAGE_ROWS;
    // Layout matches wht_pool.h (Mode::KV4, pool_pages=1):
    //   [0 .. 16*VECS_PER_PLANE) u32: K codes (32 u16 per vector)
    //   [16*VECS_PER_PLANE .. 32*VECS_PER_PLANE) u32: V codes (32 u16 per vector)
    //   [64*VECS_PER_PLANE .. 65*VECS_PER_PLANE) u16: K f16 scales
    //   [65*VECS_PER_PLANE .. 66*VECS_PER_PLANE) u16: V f16 scales
    const WORDS_PER_VEC_U16: usize = 32; // 16 u32 words = 128 4-bit nibbles
    const V_CODE_OFF_U16: usize = VECS_PER_PLANE * WORDS_PER_VEC_U16;
    const K_SCALE_OFF_U16: usize = 2 * V_CODE_OFF_U16;
    const V_SCALE_OFF_U16: usize = K_SCALE_OFF_U16 + VECS_PER_PLANE;
    debug_assert_eq!(page_words.len(), V_SCALE_OFF_U16 + VECS_PER_PLANE);

    let lut = inkspren_core::ikv::h2f_lut();
    let mut vec_f32 = [0.0f32; HD];

    for g in 0..NKV {
        let head_idx = slot_ord * NKV + g;
        for (rel, row) in local_rows.clone().enumerate() {
            let at = g * PAGE_ROWS + row;
            let dst = head_idx * row_words + (dst_row_off + rel) * HD;

            for value in [false, true] {
                let code_off = (if value { V_CODE_OFF_U16 } else { 0 }) + at * WORDS_PER_VEC_U16;
                let sc_bits = page_words[(if value { V_SCALE_OFF_U16 } else { K_SCALE_OFF_U16 }) + at];
                let scale = lut[sc_bits as usize];

                for w_idx in 0..16usize {
                    let lo = u32::from(page_words[code_off + 2 * w_idx]);
                    let hi = u32::from(page_words[code_off + 2 * w_idx + 1]);
                    let word = lo | (hi << 16);
                    let base_d = w_idx * 8;
                    for sub in 0..8usize {
                        let q = ((word >> (sub * 4)) & 0xF) as i32 - 8;
                        vec_f32[base_d + sub] = (q as f32) * scale;
                    }
                }
                wht128_inplace(&mut vec_f32);
                let target = if value {
                    &mut out.values[dst..dst + HD]
                } else {
                    &mut out.keys[dst..dst + HD]
                };
                for d in 0..HD {
                    let v = vec_f32[d] * wht_pool_sign(visit, g as u32, d as u32);
                    target[d] = inkspren_core::ikv::f32_to_f16(v);
                }
            }
        }
    }
}

#[cfg(feature = "cartridge")]
impl Engine {
    fn write_preencoded_planes_slice(
        &mut self,
        family: Family,
        dst_rows: Range<usize>,
        k_buf: &[u16],
        v_buf: &[u16],
        buf_rows: usize,
        buf_slice: Range<usize>,
    ) -> Result<()> {
        let encoding = self.cache.encoding();
        let vw = encoding.vector_words();
        let heads: Vec<[usize; 3]> = (0..N_SLOT)
            .filter(|&s| self.cache.is_full(s) == (family == Family::Full))
            .flat_map(|s| {
                let (k, v, cap) = self.cache.slot(s);
                (0..NKV).map(move |g| {
                    let cap = cap as usize;
                    [k as usize + g * cap * vw, v as usize + g * cap * vw, cap]
                })
            })
            .collect();
        debug_assert_eq!(dst_rows.len(), buf_slice.len());
        let head_stride = buf_rows * vw;
        if k_buf.len() != heads.len() * head_stride || v_buf.len() != k_buf.len() {
            return Err(CartridgeGpuError::InvalidKvGeometry.into());
        }
        let dev = &mut self.device;
        let dst = match family {
            Family::Full => dev.full.buffer_mut(),
            Family::Sliding => dev.swa.buffer_mut(),
        };
        for (i, [kb, vb, cap]) in heads.into_iter().enumerate() {
            let base = i * head_stride + buf_slice.start * vw;
            transfer_ranges(dst_rows.clone(), cap, |physical, logical| {
                let local = base + logical.start * vw..base + logical.end * vw;
                let words = physical.start * vw..physical.end * vw;
                dev.stream.memcpy_htod(
                    &k_buf[local.clone()],
                    &mut dst.slice_mut(kb + words.start..kb + words.end),
                )?;
                dev.stream.memcpy_htod(
                    &v_buf[local],
                    &mut dst.slice_mut(vb + words.start..vb + words.end),
                )?;
                Ok(())
            })?;
        }
        Ok(())
    }

    fn write_encoded_planes(
        &mut self,
        family: Family,
        rows: Range<usize>,
        values: &Planes,
    ) -> Result<()> {
        let encoding = self.cache.encoding();
        let (k_encoded, v_encoded);
        let (k_src, v_src): (&[u16], &[u16]) = if encoding.is_kv8() {
            let total = values.keys.len() / 2;
            let mut ke = vec![0u16; total];
            let mut ve = vec![0u16; total];
            encode_fp16_rows_to_kv8(&values.keys, &mut ke);
            encode_fp16_rows_to_kv8(&values.values, &mut ve);
            k_encoded = ke;
            v_encoded = ve;
            (&k_encoded, &v_encoded)
        } else {
            (&values.keys, &values.values)
        };
        self.write_preencoded_planes_slice(
            family,
            rows.clone(),
            k_src,
            v_src,
            rows.len(),
            0..rows.len(),
        )
    }

    /// Splice `cart[src]` directly into the live KV cache at `dst_start..dst_start + src.len()`,
    /// supporting dense FP16, dense KV8, and hybrid WHT sparse KV4 (including automatic
    /// dense -> sparse KV4 migration on VRAM headroom pressure).
    /// Returns `Ok(Some(mode_label))` on success, or `Ok(None)` if the active pager mode
    /// does not use a recent ring (caller falls back to normal prefill).
    pub(crate) fn splice_cartridge_range(
        &mut self,
        cart: &inkspren_core::ikv::MountedIkv,
        ids: &[u32],
        src: Range<usize>,
        dst_start: usize,
        is_eof: bool,
    ) -> Result<Option<&'static str>> {
        if ids.is_empty() || ids.len() != src.len() {
            return Err(CartridgeGpuError::InvalidMountedIds.into());
        }
        // Only dense or hybrid WHT sparse KV4 (recent ring) is supported for direct splice.
        if self
            .pager
            .as_ref()
            .is_some_and(|p| p.wht.as_ref().is_none_or(|w| w.recent.is_none()))
        {
            return Ok(None);
        }
        // The automatic dense -> sparse KV4 migration exists only in the ROCm build; elsewhere a
        // KV4 policy always means the ordinary pager, which has no recent ring to splice into.
        #[cfg(feature = "rocm")]
        let auto_sparse = self.pager_policy.auto_sparse;
        #[cfg(not(feature = "rocm"))]
        let auto_sparse = false;
        if self.pager.is_none() && self.pager_policy.kv4.is_some() && !auto_sparse {
            return Ok(None);
        }

        const BATCH_ROWS: usize = 4096;
        const CHUNK_ROWS: usize = super::cache::pager::wht::PAGE_ROWS;
        let len = ids.len();
        let dst_end = dst_start
            .checked_add(len)
            .ok_or(CartridgeGpuError::PositionOverflow)?;
        let encoding = self.cache.encoding();
        let full_slots: Vec<usize> = (0..N_SLOT).filter(|&s| self.cache.is_full(s)).collect();
        let full_heads = full_slots.len() * NKV;

        // Pre-allocate reusable scratch buffers once for the entire splice (zero per-batch page faults).
        let max_batch = len.min(BATCH_ROWS);
        let mut k_kv8 = if encoding.is_kv8() {
            vec![0u16; full_heads * max_batch * (HD / 2)]
        } else {
            Vec::new()
        };
        let mut v_kv8 = if encoding.is_kv8() {
            vec![0u16; full_heads * max_batch * (HD / 2)]
        } else {
            Vec::new()
        };
        let mut io_buf = Vec::new();

        let mut batch_off = 0usize;
        while batch_off < len {
            let batch_len = (len - batch_off).min(BATCH_ROWS);
            let (k_fp16, v_fp16);
            let (k_buf, v_buf): (&[u16], &[u16]) = if encoding.is_kv8() {
                let words = full_heads * batch_len * (HD / 2);
                cart.decode_full_kv_range_kv8_into(
                    src.start + batch_off,
                    src.start + batch_off + batch_len,
                    &mut k_kv8[..words],
                    &mut v_kv8[..words],
                    &mut io_buf,
                )?;
                (&k_kv8[..words], &v_kv8[..words])
            } else {
                let (keys, values, _, _) = cart.decode_full_kv_range(
                    src.start + batch_off,
                    src.start + batch_off + batch_len,
                )?;
                k_fp16 = keys;
                v_fp16 = values;
                (&k_fp16, &v_fp16)
            };

            // Fast path: if still dense and dense reserve covers the full batch, upload in one pass.
            let mut sub = 0usize;
            if self.pager.is_none() {
                let cur = dst_start + batch_off;
                let cur_end = cur + batch_len;
                self.prepare_range(cur, cur_end)?;
                if self.pager.is_none() {
                    self.reserve_token_tape(cur_end)?;
                    self.write_preencoded_planes_slice(
                        Family::Full,
                        cur..cur_end,
                        k_buf,
                        v_buf,
                        batch_len,
                        0..batch_len,
                    )?;
                    self.set_tokens(cur, &ids[batch_off..batch_off + batch_len])?;
                    sub = batch_len;
                }
            }

            // Hybrid WHT sparse KV4 path (or if prepare_range just migrated to sparse KV4):
            // stream 128-row (PAGE_ROWS) sub-chunks from the already-encoded batch buffer.
            while sub < batch_len {
                let chunk = (batch_len - sub).min(CHUNK_ROWS);
                let cur = dst_start + batch_off + sub;
                let cur_end = cur + chunk;
                self.prepare_range(cur, cur_end)?;
                if self
                    .pager
                    .as_ref()
                    .is_some_and(|p| p.wht.as_ref().is_none_or(|w| w.recent.is_none()))
                {
                    return Ok(None);
                }
                self.reserve_token_tape(cur_end)?;
                self.write_preencoded_planes_slice(
                    Family::Full,
                    cur..cur_end,
                    k_buf,
                    v_buf,
                    batch_len,
                    sub..sub + chunk,
                )?;
                if let Some(pager) = &mut self.pager {
                    let overhead = pager.allocated_workspace().0;
                    if let Some(pool) = &mut pager.wht {
                        if pool.recent.is_some() {
                            for &slot in &full_slots {
                                let (k, v, cap) = self.cache.slot(slot);
                                pool.import_until(
                                    &self.device,
                                    overhead,
                                    slot,
                                    [k as usize, v as usize, cap as usize],
                                    cur_end,
                                    encoding,
                                    false,
                                )?;
                            }
                        }
                    }
                }
                self.set_tokens(cur, &ids[batch_off + sub..batch_off + sub + chunk])?;
                sub += chunk;
            }
            batch_off += batch_len;
        }

        // Write SWA tail & short-conv state.
        let tail_len = len.min(EXT);
        let use_eof_tail = is_eof
            && cart.swa_tail_len() >= tail_len
            && (src.start == 0 || len >= EXT);
        if use_eof_tail {
            let (keys, values, _) = cart.decode_sliding_range(src.end - tail_len..src.end)?;
            let (conv, _) = cart.decode_convolution_tail()?;
            self.write_encoded_planes(
                Family::Sliding,
                dst_end - tail_len..dst_end,
                &Planes { keys, values },
            )?;
            self.device.cartridge_set_conv(&conv)?;
        } else {
            let swa_heads = (0..N_SLOT).filter(|&s| !self.cache.is_full(s)).count() * NKV;
            let words = swa_heads * tail_len * HD;
            self.write_encoded_planes(
                Family::Sliding,
                dst_end - tail_len..dst_end,
                &Planes {
                    keys: vec![0u16; words],
                    values: vec![0u16; words],
                },
            )?;
            self.device.cartridge_set_conv(&vec![0.0f32; CONV_WORDS])?;
        }

        self.device.stream.synchronize()?;

        #[cfg(all(feature = "rocm", feature = "iq3"))]
        if self.draft.is_some() && !self.seek_draft_empty(dst_end)? {
            self.bypass_drafting("spliced cartridge without paired drafter history", false)?;
        }

        let mode = if self.pager.is_some() {
            "sparse-kv4"
        } else if encoding.is_kv8() {
            "dense-kv8"
        } else {
            "dense-fp16"
        };
        Ok(Some(mode))
    }
}

#[cfg(test)]
#[test]
fn kv8_encoder_round_trips_scale_and_values() {
    let lut = inkspren_core::ikv::h2f_lut();
    // Build a 128-element FP16 row with known values.
    let mut src = [0u16; HD];
    let mut expected = [0.0f32; HD];
    for i in 0..HD {
        // Use small exact half values in [-4.0, 4.0]
        let sign: u16 = if i % 2 == 0 { 0 } else { 0x8000 };
        let exp: u16 = 15; // 1.0..2.0
        let mant: u16 = ((i as u16) & 15) << 6;
        src[i] = sign | (exp << 10) | mant;
        expected[i] = lut[src[i] as usize];
    }
    let mut dst = [0u16; HD / 2];
    encode_fp16_rows_to_kv8(&src, &mut dst);
    let mut bytes = [0i8; HD];
    for j in 0..(HD / 2) {
        let [b0, b1] = dst[j].to_le_bytes();
        bytes[2 * j] = b0 as i8;
        bytes[2 * j + 1] = b1 as i8;
    }
    // Recover stored 8-bit scale code from LSBs of bytes[0..8].
    let mut code = 0u32;
    for lane in 0..8 {
        code |= (((bytes[lane] as u8) & 1) as u32) << (7 - lane);
    }
    let s = kv8_scale(code);
    for i in 0..HD {
        let deq = bytes[i] as f32 * s;
        assert!(
            (deq - expected[i]).abs() <= 2.5 * s,
            "lane {i}: deq={deq} expected={} scale={s}",
            expected[i]
        );
    }
    // Also verify decode_kv8_row_to_fp16 round-trips cleanly.
    let mut decoded = [0u16; HD];
    decode_kv8_row_to_fp16(&dst, &mut decoded);
    for i in 0..HD {
        let v = lut[decoded[i] as usize];
        assert!(
            (v - expected[i]).abs() <= 2.5 * s + 1e-2,
            "decoded lane {i}: got={v} expected={} scale={s}",
            expected[i]
        );
    }
}

#[cfg(all(test, feature = "cartridge"))]
#[test]
fn wht_kv4_page_decode_round_trips_rotated_nibbles() {
    const PAGE_ROWS: usize = super::cache::pager::wht::PAGE_ROWS;
    const VECS_PER_PLANE: usize = NKV * PAGE_ROWS;
    const WORDS_PER_VEC_U16: usize = 32;
    const V_CODE_OFF_U16: usize = VECS_PER_PLANE * WORDS_PER_VEC_U16;
    const K_SCALE_OFF_U16: usize = 2 * V_CODE_OFF_U16;
    const V_SCALE_OFF_U16: usize = K_SCALE_OFF_U16 + VECS_PER_PLANE;

    let mut page = vec![0u16; V_SCALE_OFF_U16 + VECS_PER_PLANE];
    let visit = 5u32;
    let g = 3usize;
    let row = 7usize;
    let at = g * PAGE_ROWS + row;

    // Construct a known K vector and pack it using wht_pool.h's exact forward path.
    let mut orig = [0.0f32; HD];
    for d in 0..HD {
        orig[d] = ((d as f32) - 64.0) * 0.05;
    }
    let mut rot = [0.0f32; HD];
    for d in 0..HD {
        rot[d] = orig[d] * wht_pool_sign(visit, g as u32, d as u32);
    }
    wht128_inplace(&mut rot);
    let max_abs = rot.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let sc = (max_abs / 7.0).max(1e-7);
    let sc_f16 = inkspren_core::ikv::f32_to_f16(sc);
    page[K_SCALE_OFF_U16 + at] = sc_f16;
    let code_off = at * WORDS_PER_VEC_U16;
    for w_idx in 0..16usize {
        let mut word = 0u32;
        for sub in 0..8usize {
            let q = ((rot[w_idx * 8 + sub] / sc).round_ties_even() as i32).clamp(-7, 7) + 8;
            word |= (q as u32 & 0xF) << (sub * 4);
        }
        page[code_off + 2 * w_idx] = (word & 0xFFFF) as u16;
        page[code_off + 2 * w_idx + 1] = (word >> 16) as u16;
    }

    let mut out = Planes {
        keys: vec![0u16; NKV * 2 * HD],
        values: vec![0u16; NKV * 2 * HD],
    };
    decode_wht_kv4_page_rows(&page, visit, row..row + 1, 0, 1, 2 * HD, &mut out);
    let lut = inkspren_core::ikv::h2f_lut();
    let dst = g * (2 * HD) + HD;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut mse = 0.0f64;
    for d in 0..HD {
        let got = lut[out.keys[dst + d] as usize] as f64;
        let exp = orig[d] as f64;
        dot += got * exp;
        na += got * got;
        nb += exp * exp;
        mse += (got - exp) * (got - exp);
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    let rmse = (mse / HD as f64).sqrt();
    assert!(cos > 0.99, "unexpectedly low WHT-KV4 cosine similarity: {cos}");
    assert!(rmse < 0.30, "unexpectedly large WHT-KV4 RMSE: {rmse}");
}
