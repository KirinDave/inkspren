//! `.ikv` Pre-Processed File-to-KV Cartridges & Instant Multi-File Stitching for Inkling 2 Mini.
//!
//! Because Inkling 2 Mini has **zero RoPE** on stored K/V vectors (positional structure enters solely
//! via dynamic relative bias `r . B[d]` for `d < EXT = 1024` and query log-scale `tau`), arbitrary files
//! and directories can be pre-compiled ONCE into compact `.ikv` binary cartridges and instantly mounted
//! + stitched behind ANY agent's system prompt in milliseconds instead of re-prefilling.
//!
//! Format & OOM-safety highlights:
//! - Versioned `IKV1` binary format with all 6 payload sections **4096-byte aligned** for direct
//!   `F_NOCACHE` `pread` (macOS unified buffer cache never bloats RAM on large 64K-256K+ archives).
//! - Three KV storage codecs:
//!   - `0 = FP16`      : exact archival fp16 (`512 B` per K+V pair; bit-exact 1-file roundtrip)
//!   - `1 = WHT_KV4`   : WHT-128 + Rademacher + 4-bit Lloyd-Max + per-head DC key mean (`132 B` / pair, `3.88x`)
//!   - `2 = WHT_K3V2`  : WHT-128 + Rademacher + 3-bit centered K (`50 B`) + 2-bit V (`34 B`) Lloyd-Max (`84 B` / pair, `6.10x`!)
//! - Page-major 64-token Full-attention pages (`4096 * pair_bytes` per page -> naturally 4 KiB aligned!)
//!   plus compact `144 B` per-`(page, slot, head)` `WHT-2bit` sub-block sketches & `(k_mean, v_mean)`
//!   background centroids so opening a 256K `.ikv` reads `< 100 MiB` (`< 20 ms`) and supports demand-reading
//!   only top-K pages from NVMe.
//! - Multi-file stitching loads Full KV for all files, skips SWA completely for earlier files outside
//!   the live 1024-token tail window (when `recompute_seam == 0`), and optionally refreshes boundary seams
//!   (`recompute_seam`, default 0 tokens/file). Independent file packs strip the canonical sink prefix.

use crate::tokenizer::Tokenizer;
use std::fs::File;
use std::io::Write;
#[cfg(target_os = "macos")]
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

mod compile;
mod tail;
#[cfg(test)]
#[path = "tests.rs"]
mod compile_tests;
pub use compile::{write_cartridge_checked, ReadState, StateResult};
// IKV1 wire geometry is fixed independently of the selected runtime backend.
const EXT: usize = 1024;
pub const HD: usize = 128;
pub const NKV: usize = 8;
const NCH: usize = 2 * NKV * HD + 2 * 2304;
// =============================================================================
// Format constants & flags
// =============================================================================

pub const IKV_MAGIC: [u8; 8] = *b"IKV1\0\0\0\0";
pub const IKV_VERSION: u32 = 1;
pub const IKV_ALIGN: u64 = 4096;
pub const IKV_PAGE_TOKS: usize = 64;
pub const IKV_N_FULL: usize = 8;
pub const IKV_N_SWA: usize = 40;
pub const IKV_SWA_RECENT: usize = 256;
pub const IKV_PAGE_SKETCH_BYTES: usize = 144;

/// Exact FP16 storage (`512 B` per K+V pair).
pub const KV_FMT_FP16: u32 = 0;
/// WHT-128 + Rademacher + 4-bit Lloyd-Max + per-head DC key mean (`132 B` per K+V pair, 3.88x).
pub const KV_FMT_WHT_KV4: u32 = 1;
/// WHT-128 + Rademacher + 3-bit DC-centered K (`50 B`) + 2-bit V (`34 B`) Lloyd-Max (`84 B` per K+V pair, 6.10x).
pub const KV_FMT_WHT_K3V2: u32 = 2;

/// `cs_tail` stored as exact FP32 (`3.66 MiB`) instead of FP16 (`1.83 MiB`) for bit-exact archival roundtrips.
pub const IKV_FLAG_CS_FP32: u32 = 1 << 0;
/// Packed with a short canonical sink-absorber prefix that was stripped before writing the cartridge.
pub const IKV_FLAG_PREFIX_CONDITIONED: u32 = 1 << 1;
/// SWA tail stored in tiered precision: older up to 768 tokens in `WHT_KV2`, newest up to 256 tokens in `WHT_KV4`.
pub const IKV_FLAG_SWA_TIERED: u32 = 1 << 2;

const N_THREADS: usize = 8;
const STREAM_PAGE_BATCH: usize = 16; // 16 pages = 1024 tokens per streaming read/write batch (<= 32 MiB peak!)
const FIXED_HEADER_BYTES: usize = 168;
const MAX_SOURCE_NAME_BYTES: usize = 3800;

/// Canonical ~16-token sink-absorber prefix stripped during prefix-conditioned packing.
/// Absorbs token-0 attention sink energy and initializes conv state before token 0 of the file.
const CANONICAL_SINK_PREFIX: &str =
    "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Reference files:\n";

pub fn canonical_file_prefix(tk: &Tokenizer) -> Vec<u32> {
    tk.encode(CANONICAL_SINK_PREFIX, true)
}

// =============================================================================
// Exact Gaussian N(0, 1) Lloyd-Max tables (Max 1960, verified to 7 decimals)
// =============================================================================

const LM2_VAL: [f32; 4] = [-1.5104176, -0.4527800, 0.4527800, 1.5104176];
const LM2_THR: [f32; 3] = [-0.9815988, 0.0, 0.9815988];

const LM3_VAL: [f32; 8] = [
    -2.1519457, -1.3439093, -0.7560053, -0.2450942, 0.2450942, 0.7560053, 1.3439093, 2.1519457,
];
const LM3_THR: [f32; 7] = [
    -1.7479275, -1.0499573, -0.5005497, 0.0, 0.5005497, 1.0499573, 1.7479275,
];

const LM4_VAL: [f32; 16] = [
    -2.7325896, -2.0690172, -1.6180464, -1.2562312, -0.9423405, -0.6567591, -0.3880483, -0.1283950,
    0.1283950, 0.3880483, 0.6567591, 0.9423405, 1.2562312, 1.6180464, 2.0690172, 2.7325896,
];
const LM4_THR: [f32; 15] = [
    -2.4008034, -1.8435318, -1.4371388, -1.0992858, -0.7995498, -0.5224037, -0.2582217, 0.0,
    0.2582217, 0.5224037, 0.7995498, 1.0992858, 1.4371388, 1.8435318, 2.4008034,
];

// =============================================================================
// FP16, FNV-1a, Math & Self-Contained WHT-128 + Lloyd-Max Codec
// =============================================================================

static H2F_LUT: OnceLock<Vec<f32>> = OnceLock::new();

#[inline]
pub fn h2f_lut() -> &'static [f32] {
    H2F_LUT.get_or_init(|| {
        (0..65536u32)
            .map(|h| {
                let sg = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
                let e = ((h >> 10) & 31) as i32;
                let m = (h & 1023) as f32;
                if e == 0 {
                    sg * m * 2f32.powi(-24)
                } else if e == 31 {
                    0.0
                } else {
                    sg * (1.0 + m / 1024.0) * 2f32.powi(e - 15)
                }
            })
            .collect()
    })
}

#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    if !v.is_finite() {
        return if v.is_nan() {
            0
        } else if v.is_sign_negative() {
            0xFBFF
        } else {
            0x7BFF
        };
    }
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    if v == 0.0 || exp < -10 {
        return sign;
    }
    if exp <= 0 {
        let mant = (bits & 0x7fffff) | 0x800000;
        let shift = (14 - exp) as u32;
        let sub = mant >> shift;
        let rem = mant & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let round = if rem > half || (rem == half && (sub & 1) == 1) {
            1
        } else {
            0
        };
        return sign | ((sub + round) as u16);
    }
    let mant = (bits >> 13) & 0x3ff;
    let rem = bits & 0x1fff;
    let mut h = ((exp as u32) << 10 | mant)
        + if rem > 0x1000 || (rem == 0x1000 && (mant & 1) == 1) {
            1
        } else {
            0
        };
    if h >= 0x7c00 {
        h = 0x7bff;
    }
    sign | (h as u16)
}

#[inline]
pub fn fnv1a_bytes(data: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[inline]
fn align_up(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn rademacher_signs(is_swa: bool, slot_idx: usize, is_v: usize, g: usize) -> [f32; HD] {
    let seed = ((is_swa as u64) << 40)
        ^ ((slot_idx as u64) << 16)
        ^ ((is_v as u64) << 8)
        ^ (g as u64)
        ^ 0x494B_5631_A5A5_5A5Au64;
    let mut st = seed;
    let mut s = [1.0f32; HD];
    let b0 = splitmix64(&mut st);
    let b1 = splitmix64(&mut st);
    for i in 0..64 {
        s[i] = if (b0 >> i) & 1 == 0 { 1.0 } else { -1.0 };
        s[64 + i] = if (b1 >> i) & 1 == 0 { 1.0 } else { -1.0 };
    }
    s
}

/// Exact normalized 128-point Fast Walsh-Hadamard Transform (`H_128 * x`, symmetric & self-inverse).
#[inline]
fn wht_128(x: &mut [f32; HD]) {
    let mut h = 1usize;
    while h < HD {
        let step = h * 2;
        let mut i = 0;
        while i < HD {
            for j in i..i + h {
                let u = x[j];
                let v = x[j + h];
                x[j] = u + v;
                x[j + h] = u - v;
            }
            i += step;
        }
        h = step;
    }
    const INV_SQRT_128: f32 = 0.08838834764831845;
    for v in x.iter_mut() {
        *v *= INV_SQRT_128;
    }
}

#[inline]
fn rotate_fwd(x: &[f32; HD], signs: &[f32; HD]) -> [f32; HD] {
    let mut y = [0.0f32; HD];
    for c in 0..HD {
        y[c] = x[c] * signs[c];
    }
    wht_128(&mut y);
    y
}

#[inline]
fn rotate_inv(y: &[f32; HD], signs: &[f32; HD]) -> [f32; HD] {
    let mut x = *y;
    wht_128(&mut x);
    for c in 0..HD {
        x[c] *= signs[c];
    }
    x
}

#[inline(always)]
fn vec_rms(y: &[f32; HD]) -> f32 {
    let mut acc = [0.0f32; 8];
    for c in (0..HD).step_by(8) {
        for u in 0..8 {
            let v = y[c + u];
            acc[u] += v * v;
        }
    }
    let ss = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    (ss * (1.0 / HD as f32)).sqrt()
}

#[inline(always)]
fn quant_lm2(u: f32) -> u8 {
    ((u >= LM2_THR[0]) as u8) + ((u >= LM2_THR[1]) as u8) + ((u >= LM2_THR[2]) as u8)
}

#[inline(always)]
fn quant_lm3(u: f32) -> u32 {
    if u < 0.0 {
        if u < LM3_THR[1] {
            if u < LM3_THR[0] { 0 } else { 1 }
        } else if u < LM3_THR[2] {
            2
        } else {
            3
        }
    } else if u < LM3_THR[5] {
        if u < LM3_THR[4] { 4 } else { 5 }
    } else if u < LM3_THR[6] {
        6
    } else {
        7
    }
}

#[inline(always)]
fn quant_lm4(u: f32) -> u8 {
    if u < 0.0 {
        if u < LM4_THR[3] {
            if u < LM4_THR[1] {
                if u < LM4_THR[0] { 0 } else { 1 }
            } else if u < LM4_THR[2] {
                2
            } else {
                3
            }
        } else if u < LM4_THR[5] {
            if u < LM4_THR[4] { 4 } else { 5 }
        } else if u < LM4_THR[6] {
            6
        } else {
            7
        }
    } else if u < LM4_THR[11] {
        if u < LM4_THR[9] {
            if u < LM4_THR[8] { 8 } else { 9 }
        } else if u < LM4_THR[10] {
            10
        } else {
            11
        }
    } else if u < LM4_THR[13] {
        if u < LM4_THR[12] { 12 } else { 13 }
    } else if u < LM4_THR[14] {
        14
    } else {
        15
    }
}

/// Encode already-rotated 128-dim vector into 2-bit Lloyd-Max: `32 B` codes + `2 B` f16 RMS scale = `34 B`.
#[inline]
fn pack_rot_lm2(y: &[f32; HD], out: &mut [u8]) {
    debug_assert_eq!(out.len(), 34);
    let rms = vec_rms(y);
    if rms <= 1e-12 {
        out.fill(0);
        return;
    }
    let sc_h = f32_to_f16(rms);
    let rms_q = h2f_lut()[sc_h as usize];
    if rms_q <= 1e-12 {
        out.fill(0);
        return;
    }
    let inv = 1.0 / rms_q;
    for i in 0..32 {
        let c = i * 4;
        let q0 = quant_lm2(y[c] * inv);
        let q1 = quant_lm2(y[c + 1] * inv);
        let q2 = quant_lm2(y[c + 2] * inv);
        let q3 = quant_lm2(y[c + 3] * inv);
        out[i] = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6);
    }
    let sb = sc_h.to_le_bytes();
    out[32] = sb[0];
    out[33] = sb[1];
}

/// Decode 2-bit Lloyd-Max (`34 B`) into rotated 128-dim vector.
#[inline]
fn unpack_rot_lm2(src: &[u8], lut: &[f32], y: &mut [f32; HD]) {
    debug_assert_eq!(src.len(), 34);
    let sc_h = u16::from_le_bytes([src[32], src[33]]);
    let rms = lut[sc_h as usize];
    if rms == 0.0 {
        y.fill(0.0);
        return;
    }
    let v0 = LM2_VAL[0] * rms;
    let v1 = LM2_VAL[1] * rms;
    let v2 = LM2_VAL[2] * rms;
    let v3 = LM2_VAL[3] * rms;
    let tbl = [v0, v1, v2, v3];
    for i in 0..32 {
        let b = src[i] as usize;
        let c = i * 4;
        y[c] = tbl[b & 3];
        y[c + 1] = tbl[(b >> 2) & 3];
        y[c + 2] = tbl[(b >> 4) & 3];
        y[c + 3] = tbl[(b >> 6) & 3];
    }
}

/// Encode already-rotated 128-dim vector into 3-bit Lloyd-Max: `48 B` packed codes + `2 B` f16 RMS scale = `50 B`.
#[inline]
fn pack_rot_lm3(y: &[f32; HD], out: &mut [u8]) {
    debug_assert_eq!(out.len(), 50);
    let rms = vec_rms(y);
    if rms <= 1e-12 {
        out.fill(0);
        return;
    }
    let sc_h = f32_to_f16(rms);
    let rms_q = h2f_lut()[sc_h as usize];
    if rms_q <= 1e-12 {
        out.fill(0);
        return;
    }
    let inv = 1.0 / rms_q;
    for grp in 0..16 {
        let c = grp * 8;
        let bits: u32 = quant_lm3(y[c] * inv)
            | (quant_lm3(y[c + 1] * inv) << 3)
            | (quant_lm3(y[c + 2] * inv) << 6)
            | (quant_lm3(y[c + 3] * inv) << 9)
            | (quant_lm3(y[c + 4] * inv) << 12)
            | (quant_lm3(y[c + 5] * inv) << 15)
            | (quant_lm3(y[c + 6] * inv) << 18)
            | (quant_lm3(y[c + 7] * inv) << 21);
        let o = grp * 3;
        out[o] = (bits & 0xFF) as u8;
        out[o + 1] = ((bits >> 8) & 0xFF) as u8;
        out[o + 2] = ((bits >> 16) & 0xFF) as u8;
    }
    let sb = sc_h.to_le_bytes();
    out[48] = sb[0];
    out[49] = sb[1];
}

/// Decode 3-bit Lloyd-Max (`50 B`) into rotated 128-dim vector.
#[inline]
fn unpack_rot_lm3(src: &[u8], lut: &[f32], y: &mut [f32; HD]) {
    debug_assert_eq!(src.len(), 50);
    let sc_h = u16::from_le_bytes([src[48], src[49]]);
    let rms = lut[sc_h as usize];
    if rms == 0.0 {
        y.fill(0.0);
        return;
    }
    let mut tbl = [0.0f32; 8];
    for i in 0..8 {
        tbl[i] = LM3_VAL[i] * rms;
    }
    for grp in 0..16 {
        let o = grp * 3;
        let bits: u32 = (src[o] as u32) | ((src[o + 1] as u32) << 8) | ((src[o + 2] as u32) << 16);
        let c = grp * 8;
        y[c] = tbl[(bits & 7) as usize];
        y[c + 1] = tbl[((bits >> 3) & 7) as usize];
        y[c + 2] = tbl[((bits >> 6) & 7) as usize];
        y[c + 3] = tbl[((bits >> 9) & 7) as usize];
        y[c + 4] = tbl[((bits >> 12) & 7) as usize];
        y[c + 5] = tbl[((bits >> 15) & 7) as usize];
        y[c + 6] = tbl[((bits >> 18) & 7) as usize];
        y[c + 7] = tbl[((bits >> 21) & 7) as usize];
    }
}

/// Encode already-rotated 128-dim vector into 4-bit Lloyd-Max: `64 B` nibbles + `2 B` f16 RMS scale = `66 B`.
#[inline]
fn pack_rot_lm4(y: &[f32; HD], out: &mut [u8]) {
    debug_assert_eq!(out.len(), 66);
    let rms = vec_rms(y);
    if rms <= 1e-12 {
        out.fill(0);
        return;
    }
    let sc_h = f32_to_f16(rms);
    let rms_q = h2f_lut()[sc_h as usize];
    if rms_q <= 1e-12 {
        out.fill(0);
        return;
    }
    let inv = 1.0 / rms_q;
    for i in 0..64 {
        let c = i * 2;
        let q0 = quant_lm4(y[c] * inv);
        let q1 = quant_lm4(y[c + 1] * inv);
        out[i] = q0 | (q1 << 4);
    }
    let sb = sc_h.to_le_bytes();
    out[64] = sb[0];
    out[65] = sb[1];
}

/// Decode 4-bit Lloyd-Max (`66 B`) into rotated 128-dim vector.
#[inline]
fn unpack_rot_lm4(src: &[u8], lut: &[f32], y: &mut [f32; HD]) {
    debug_assert_eq!(src.len(), 66);
    let sc_h = u16::from_le_bytes([src[64], src[65]]);
    let rms = lut[sc_h as usize];
    if rms == 0.0 {
        y.fill(0.0);
        return;
    }
    let mut tbl = [0.0f32; 16];
    for i in 0..16 {
        tbl[i] = LM4_VAL[i] * rms;
    }
    for i in 0..64 {
        let b = src[i] as usize;
        let c = i * 2;
        y[c] = tbl[b & 0xF];
        y[c + 1] = tbl[b >> 4];
    }
}

#[inline]
fn dot128(a: &[f32; HD], b: &[f32; HD]) -> f32 {
    let mut acc = [0.0f32; 8];
    for c in (0..HD).step_by(8) {
        for u in 0..8 {
            acc[u] += a[c + u] * b[c + u];
        }
    }
    (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7])
}

#[inline]
fn dot_rot_lm2(q_rot: &[f32; HD], code34: &[u8], lut: &[f32]) -> f32 {
    let sc_h = u16::from_le_bytes([code34[32], code34[33]]);
    let rms = lut[sc_h as usize];
    if rms == 0.0 {
        return 0.0;
    }
    let mut acc = 0.0f32;
    for i in 0..32 {
        let b = code34[i] as usize;
        let c = i * 4;
        acc += q_rot[c] * LM2_VAL[b & 3]
            + q_rot[c + 1] * LM2_VAL[(b >> 2) & 3]
            + q_rot[c + 2] * LM2_VAL[(b >> 4) & 3]
            + q_rot[c + 3] * LM2_VAL[(b >> 6) & 3];
    }
    acc * rms
}

#[inline]
pub fn kv_fmt_name(kv_format: u32) -> &'static str {
    match kv_format {
        KV_FMT_FP16 => "FP16",
        KV_FMT_WHT_KV4 => "WHT_KV4",
        KV_FMT_WHT_K3V2 => "WHT_K3V2",
        _ => "UNKNOWN",
    }
}

#[inline]
pub fn kv_bits_to_format(kv_bits: u32) -> u32 {
    match kv_bits {
        16 => KV_FMT_FP16,
        4 => KV_FMT_WHT_KV4,
        3 | 2 | 0 => KV_FMT_WHT_K3V2,
        _ => KV_FMT_WHT_K3V2,
    }
}

/// Canonical `// === FILE: <rel_path> ===\n...` document framing shared between `pack` and shadow `.ikv`.
pub fn format_file_document(rel_path: &str, text: &str) -> String {
    let mut doc = String::with_capacity(text.len() + rel_path.len() + 32);
    doc.push_str(&format!("// === FILE: {rel_path} ===\n"));
    doc.push_str(text);
    if !doc.ends_with('\n') {
        doc.push('\n');
    }
    doc.push('\n');
    doc
}

/// Byte size of one `(K, V)` 128-dim pair in Full-attention pages.
#[inline]
pub fn full_pair_bytes(kv_format: u32) -> usize {
    match kv_format {
        KV_FMT_FP16 => 512,     // 256 B K + 256 B V
        KV_FMT_WHT_KV4 => 132,  // 66 B K + 66 B V
        KV_FMT_WHT_K3V2 => 84,  // 50 B K + 34 B V (6.10x smaller than FP16!)
        _ => 512,
    }
}

/// Byte size of one Full-attention page (`8 slots * 8 kv_heads * 64 tokens * pair_bytes`).
/// Because `8 * 8 * 64 = 4096`, EVERY format's page stride is an EXACT multiple of 4096 bytes!
#[inline]
pub fn full_page_stride_bytes(kv_format: u32, n_full: usize, nkv: usize, page_toks: usize) -> usize {
    n_full * nkv * page_toks * full_pair_bytes(kv_format)
}

// =============================================================================
// `.ikv` Binary Header & Page Sketch Structures
// =============================================================================

#[derive(Clone, Debug)]
pub struct IkvHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub kv_format: u32,
    pub n_tokens: u64,
    pub swa_tail_len: u32,
    pub n_full_slots: u32,
    pub n_swa_slots: u32,
    pub nkv: u32,
    pub hd: u32,
    pub page_toks: u32,
    pub content_hash: u64,
    pub model_vocab: u32,
    pub source_name_len: u32,
    pub tokens_off: u64,
    pub tokens_len: u64,
    pub dc_mean_off: u64,
    pub dc_mean_len: u64,
    pub full_pages_off: u64,
    pub full_pages_len: u64,
    pub page_sketch_off: u64,
    pub page_sketch_len: u64,
    pub swa_tail_off: u64,
    pub swa_tail_len_bytes: u64,
    pub cs_tail_off: u64,
    pub cs_tail_len: u64,
    pub source_name: String,
}

impl IkvHeader {
    pub fn n_pages(&self) -> usize {
        (self.n_tokens as usize).div_ceil(self.page_toks as usize)
    }

    pub fn validate_sections(&self, file_bytes: u64) -> Result<(), crate::IkvError> {
        use crate::IkvError;
        if self.n_full_slots != IKV_N_FULL as u32 || self.n_swa_slots != IKV_N_SWA as u32
            || self.nkv != NKV as u32 || self.hd != HD as u32 || self.page_toks != IKV_PAGE_TOKS as u32
            || self.model_vocab == 0 || self.flags & !(IKV_FLAG_CS_FP32 | IKV_FLAG_PREFIX_CONDITIONED | IKV_FLAG_SWA_TIERED) != 0 {
            return Err(IkvError::IncompatibleGeometry);
        }
        let mul = |n: u64, k: u64| n.checked_mul(k).ok_or(IkvError::SectionSizeOverflow);
        let pages = self.n_pages() as u64;
        let slots = IKV_N_FULL as u64 * NKV as u64;
        let tail = self.swa_tail_len as usize;
        if tail as u64 > self.n_tokens.min(EXT as u64) {
            return Err(IkvError::IncompatibleSwaTail);
        }
        let recent = tail.min(IKV_SWA_RECENT);
        let swa_head = match (self.kv_format, self.flags & IKV_FLAG_SWA_TIERED != 0) {
            (KV_FMT_FP16, false) => tail * 512,
            (KV_FMT_WHT_KV4, false) => HD * 2 + tail * 132,
            (KV_FMT_WHT_K3V2, true) => HD * 2 + (tail - recent) * 68 + recent * 132,
            (KV_FMT_WHT_K3V2, false) => HD * 2 + tail * 132,
            _ => return Err(IkvError::IncompatibleFormatFlags),
        };
        let cs_words = (IKV_N_FULL + IKV_N_SWA) * NCH * 3;
        let sw_len = if tail == 0 { 0 } else { IKV_N_SWA * NKV * swa_head } as u64;
        let cs_len = if self.flags & IKV_FLAG_CS_FP32 != 0 { 4 * cs_words } else { 2 * cs_words } as u64;
        let sections = [
            ("tokens", self.tokens_off, self.tokens_len, mul(self.n_tokens, 4)?),
            ("DC", self.dc_mean_off, self.dc_mean_len, slots * HD as u64 * 2),
            ("Full KV", self.full_pages_off, self.full_pages_len, mul(pages, slots * IKV_PAGE_TOKS as u64 * full_pair_bytes(self.kv_format) as u64)?),
            ("sketch", self.page_sketch_off, self.page_sketch_len, mul(pages, slots * IKV_PAGE_SKETCH_BYTES as u64)?),
            ("SWA", self.swa_tail_off, self.swa_tail_len_bytes, sw_len),
            ("CS", self.cs_tail_off, self.cs_tail_len, if tail == 0 { 0 } else { cs_len }),
        ];
        let mut previous = IKV_ALIGN;
        for (name, off, len, expected) in sections {
            let end = off.checked_add(len).ok_or(IkvError::SectionOffsetOverflow)?;
            if len != expected || off < previous || off % IKV_ALIGN != 0 || end > file_bytes {
                return Err(IkvError::InvalidSection { section: name });
            }
            previous = end;
        }
        Ok(())
    }

    pub fn serialize_page(&self) -> Vec<u8> {
        let name_bytes = self.source_name.as_bytes();
        let mut name_len = name_bytes.len().min(MAX_SOURCE_NAME_BYTES);
        while !self.source_name.is_char_boundary(name_len) {
            name_len -= 1;
        }
        let total = align_up((FIXED_HEADER_BYTES + name_len) as u64, IKV_ALIGN) as usize;
        let mut buf = vec![0u8; total];
        let mut o = 0usize;
        let put_bytes = |buf: &mut [u8], o: &mut usize, b: &[u8]| {
            buf[*o..*o + b.len()].copy_from_slice(b);
            *o += b.len();
        };
        put_bytes(&mut buf, &mut o, &self.magic);
        put_bytes(&mut buf, &mut o, &self.version.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.flags.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.kv_format.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.n_tokens.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.swa_tail_len.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.n_full_slots.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.n_swa_slots.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.nkv.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.hd.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.page_toks.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.content_hash.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.model_vocab.to_le_bytes());
        put_bytes(&mut buf, &mut o, &(name_len as u32).to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.tokens_off.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.tokens_len.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.dc_mean_off.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.dc_mean_len.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.full_pages_off.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.full_pages_len.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.page_sketch_off.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.page_sketch_len.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.swa_tail_off.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.swa_tail_len_bytes.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.cs_tail_off.to_le_bytes());
        put_bytes(&mut buf, &mut o, &self.cs_tail_len.to_le_bytes());
        put_bytes(&mut buf, &mut o, &0u32.to_le_bytes()); // reserved padding to 168 B
        debug_assert_eq!(o, FIXED_HEADER_BYTES);
        put_bytes(&mut buf, &mut o, &name_bytes[..name_len]);
        buf
    }

    pub fn deserialize(buf: &[u8]) -> Result<Self, crate::IkvError> {
        use crate::IkvError;
        if buf.len() < FIXED_HEADER_BYTES {
            return Err(IkvError::TruncatedHeader { bytes: buf.len() });
        }
        let rd_u32 = |o: &mut usize| -> u32 {
            let v = u32::from_le_bytes(buf[*o..*o + 4].try_into().unwrap());
            *o += 4;
            v
        };
        let rd_u64 = |o: &mut usize| -> u64 {
            let v = u64::from_le_bytes(buf[*o..*o + 8].try_into().unwrap());
            *o += 8;
            v
        };
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&buf[0..8]);
        let mut o = 8usize;
        if magic != IKV_MAGIC {
            return Err(IkvError::InvalidMagic);
        }
        let version = rd_u32(&mut o);
        if version != IKV_VERSION {
            return Err(IkvError::UnsupportedVersion {
                version,
                expected: IKV_VERSION,
            });
        }
        let flags = rd_u32(&mut o);
        let kv_format = rd_u32(&mut o);
        if kv_format > KV_FMT_WHT_K3V2 {
            return Err(IkvError::UnsupportedCodec { format: kv_format });
        }
        let n_tokens = rd_u64(&mut o);
        let swa_tail_len = rd_u32(&mut o);
        let n_full_slots = rd_u32(&mut o);
        let n_swa_slots = rd_u32(&mut o);
        let nkv = rd_u32(&mut o);
        let hd = rd_u32(&mut o);
        let page_toks = rd_u32(&mut o);
        let content_hash = rd_u64(&mut o);
        let model_vocab = rd_u32(&mut o);
        let source_name_len = rd_u32(&mut o);
        let tokens_off = rd_u64(&mut o);
        let tokens_len = rd_u64(&mut o);
        let dc_mean_off = rd_u64(&mut o);
        let dc_mean_len = rd_u64(&mut o);
        let full_pages_off = rd_u64(&mut o);
        let full_pages_len = rd_u64(&mut o);
        let page_sketch_off = rd_u64(&mut o);
        let page_sketch_len = rd_u64(&mut o);
        let swa_tail_off = rd_u64(&mut o);
        let swa_tail_len_bytes = rd_u64(&mut o);
        let cs_tail_off = rd_u64(&mut o);
        let cs_tail_len = rd_u64(&mut o);
        let _reserved = rd_u32(&mut o);
        debug_assert_eq!(o, FIXED_HEADER_BYTES);

        if source_name_len as usize > MAX_SOURCE_NAME_BYTES {
            return Err(IkvError::SourceNameTooLong);
        }
        let name_end = FIXED_HEADER_BYTES + source_name_len as usize;
        if name_end > buf.len() {
            return Err(IkvError::SourceNamePastHeader);
        }
        let source_name = std::str::from_utf8(&buf[FIXED_HEADER_BYTES..name_end])
            .map_err(|_| IkvError::NonUtf8SourceName)?
            .to_owned();
        if n_tokens == 0 || usize::try_from(n_tokens).is_err() || page_toks == 0 {
            return Err(IkvError::InvalidTokenOrPageCount);
        }
        Ok(Self {
            magic,
            version,
            flags,
            kv_format,
            n_tokens,
            swa_tail_len,
            n_full_slots,
            n_swa_slots,
            nkv,
            hd,
            page_toks,
            content_hash,
            model_vocab,
            source_name_len,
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
            source_name,
        })
    }
}

/// Compact 144-byte per-`(page, full_slot, kv_head)` sketch record for O(1) RAM 256K mounting
/// and instant top-K page retrieval + diffuse background centroid approximation.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PageSketch {
    /// WHT-2bit sketch of sub-block 0 (tokens `0..32` centered rotated key mean): 32B codes + 2B f16 rms.
    pub sub_k0: [u8; 34],
    /// WHT-2bit sketch of sub-block 1 (tokens `32..64` centered rotated key mean): 32B codes + 2B f16 rms.
    pub sub_k1: [u8; 34],
    /// WHT-2bit background key centroid `k_mean` (centered rotated).
    pub bg_k: [u8; 34],
    /// WHT-2bit background value centroid `v_mean` (rotated).
    pub bg_v: [u8; 34],
    /// Max L2 radius `max ||k_j - k_mean||_2` in this page (FP16).
    pub k_radius: u16,
    /// Number of valid tokens in this page (`1..=64`).
    pub valid_count: u16,
    pub pad: u32,
}

const _: () = assert!(std::mem::size_of::<PageSketch>() == IKV_PAGE_SKETCH_BYTES);

impl Default for PageSketch {
    fn default() -> Self {
        Self {
            sub_k0: [0u8; 34],
            sub_k1: [0u8; 34],
            bg_k: [0u8; 34],
            bg_v: [0u8; 34],
            k_radius: 0,
            valid_count: 0,
            pad: 0,
        }
    }
}

// =============================================================================
// Mounted `.ikv` Reader (`F_NOCACHE` + Demand Page I/O)
// =============================================================================

/// An opened `.ikv` cartridge backed by an `F_NOCACHE` file handle.
/// Mounting a 256K cartridge reads ONLY the 4 KiB header, 16 KiB DC means, and 36 MiB page sketches
/// into RAM (`< 40 MiB`, `< 20 ms`), leaving the 1.3+ GiB Full-KV pages on NVMe for streaming or top-K demand reads!
pub struct MountedIkv {
    pub path: String,
    pub file: File,
    pub file_bytes: u64,
    pub header: IkvHeader,
    /// `[n_full_slots][nkv][HD]` per-head DC key means in f32 (zero when `kv_format == FP16`).
    pub dc_mean: Vec<f32>,
    /// `[n_pages][n_full_slots][nkv]` compact `144 B` page sketches.
    pub sketches: Vec<PageSketch>,
}

impl MountedIkv {
    /// Open an `.ikv` cartridge with `F_NOCACHE` enabled and load ONLY its lightweight index (header + DC + sketches).
    pub fn open(path: &str) -> crate::Result<Self> {
        use crate::{CoreError, IkvError};
        let file = File::open(path).map_err(|e| CoreError::io_context("open cartridge", path, e))?;
        let file_bytes = file
            .metadata()
            .map_err(|e| CoreError::io_context("stat cartridge", path, e))?
            .len();
        #[cfg(target_os = "macos")]
        unsafe {
            libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
        }
        let mut hdr_buf = vec![0u8; IKV_ALIGN as usize];
        if file_bytes < IKV_ALIGN {
            return Err(IkvError::FileTooSmall {
                path: path.into(),
                bytes: file_bytes,
            }
            .into());
        }
        file.read_exact_at(&mut hdr_buf, 0)
            .map_err(|e| CoreError::io_context("read cartridge header", path, e))?;
        let header = IkvHeader::deserialize(&hdr_buf)?;
        header.validate_sections(file_bytes)?;
        if header.n_full_slots as usize != IKV_N_FULL
            || header.n_swa_slots as usize != IKV_N_SWA
            || header.nkv as usize != NKV
            || header.hd as usize != HD
            || header.page_toks as usize != IKV_PAGE_TOKS
        {
            return Err(IkvError::IncompatibleGeometry.into());
        }

        // Load DC key means (16 KiB)
        let lut = h2f_lut();
        let dc_elems = IKV_N_FULL * NKV * HD;
        let mut dc_raw = vec![0u8; dc_elems * 2];
        if header.dc_mean_len as usize == dc_raw.len() {
            file.read_exact_at(&mut dc_raw, header.dc_mean_off)
                .map_err(|e| CoreError::io_context("read cartridge DC means", path, e))?;
        }
        let mut dc_mean = vec![0.0f32; dc_elems];
        for i in 0..dc_elems {
            let h = u16::from_le_bytes([dc_raw[i * 2], dc_raw[i * 2 + 1]]);
            dc_mean[i] = lut[h as usize];
        }

        // Load compact page sketches (`9 KiB / page` -> 36 MiB at 256K)
        let n_pages = header.n_pages();
        let n_sk = n_pages * IKV_N_FULL * NKV;
        let expected_sk_bytes = n_sk * IKV_PAGE_SKETCH_BYTES;
        let mut sketches = vec![PageSketch::default(); n_sk];
        if header.page_sketch_len as usize == expected_sk_bytes && expected_sk_bytes > 0 {
            let sk_bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    sketches.as_mut_ptr() as *mut u8,
                    expected_sk_bytes,
                )
            };
            file.read_exact_at(sk_bytes, header.page_sketch_off)
                .map_err(|e| CoreError::io_context("read cartridge page sketches", path, e))?;
        }

        Ok(Self {
            path: path.to_string(),
            file,
            file_bytes,
            header,
            dc_mean,
            sketches,
        })
    }


    #[inline]
    pub fn n_tokens(&self) -> usize {
        self.header.n_tokens as usize
    }

    #[inline]
    pub fn swa_tail_len(&self) -> usize {
        self.header.swa_tail_len as usize
    }

    #[inline]
    pub fn full_page_bytes(&self) -> usize {
        full_page_stride_bytes(self.header.kv_format, IKV_N_FULL, NKV, IKV_PAGE_TOKS)
    }

    /// Read the first `count` raw token IDs (`count <= n_tokens`) directly from the cartridge.
    pub fn read_tokens_prefix(&self, count: usize) -> crate::Result<Vec<u32>> {
        let n = count.min(self.n_tokens());
        self.read_tokens_range(0, n)
    }

    /// Read all `n_tokens` raw token IDs from the cartridge.
    pub fn read_all_tokens(&self) -> crate::Result<Vec<u32>> {
        self.read_tokens_range(0, self.n_tokens())
    }

    /// Read raw token IDs for range `[t_start .. t_end)` directly via `pread`.
    pub fn read_tokens_range(&self, t_start: usize, t_end: usize) -> crate::Result<Vec<u32>> {
        use crate::{CoreError, IkvError};
        let n_toks = self.n_tokens();
        if t_start > t_end || t_end > n_toks {
            return Err(IkvError::TokenRangeOutOfBounds {
                path: self.path.as_str().into(),
                start: t_start,
                end: t_end,
                total: n_toks,
            }
            .into());
        }
        let n = t_end - t_start;
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut raw = vec![0u8; n * 4];
        let off = self.header.tokens_off + (t_start as u64) * 4;
        self.file
            .read_exact_at(&mut raw, off)
            .map_err(|e| CoreError::io_context("read cartridge tokens", &self.path, e))?;
        let mut toks = Vec::with_capacity(n);
        for chunk in raw.chunks_exact(4) {
            let id = u32::from_le_bytes(chunk.try_into().unwrap());
            if id >= self.header.model_vocab {
                return Err(IkvError::TokenIdOutOfRange {
                    id,
                    vocab: self.header.model_vocab,
                }
                .into());
            }
            toks.push(id);
        }
        Ok(toks)
    }

    /// Read a single 4096-aligned Full-attention page directly via `F_NOCACHE pread` (256K demand-paging primitive).
    pub fn read_full_page(&self, page_idx: usize, out_buf: &mut [u8]) -> crate::Result<()> {
        use crate::{CoreError, IkvError};
        let pbytes = self.full_page_bytes();
        if page_idx >= self.header.n_pages() {
            return Err(IkvError::PageOutOfRange {
                page: page_idx,
                total: self.header.n_pages(),
            }
            .into());
        }
        if out_buf.len() != pbytes {
            return Err(IkvError::PageBufferLengthMismatch {
                got: out_buf.len(),
                expected: pbytes,
            }
            .into());
        }
        let off = self.header.full_pages_off + (page_idx as u64) * (pbytes as u64);
        self.file
            .read_exact_at(out_buf, off)
            .map_err(|e| CoreError::io_context("read cartridge full page", &self.path, e))
    }

    /// Score all pages for `(fi, g)` in RAM using the `WHT-2bit` sub-block sketches + `dc_mean`
    /// and return the `top_k` `(page_idx, score)` pairs for demand page reads!
    pub fn score_pages_for_query(
        &self,
        fi: usize,
        g: usize,
        q: &[f32; HD],
        top_k: usize,
    ) -> Vec<(usize, f32)> {
        let n_pages = self.header.n_pages();
        if n_pages == 0 || top_k == 0 {
            return Vec::new();
        }
        let lut = h2f_lut();
        let signs_k = rademacher_signs(false, fi, 0, g);
        let q_rot = rotate_fwd(q, &signs_k);
        let dc_base = (fi * NKV + g) * HD;
        let mut dc_arr = [0.0f32; HD];
        dc_arr.copy_from_slice(&self.dc_mean[dc_base..dc_base + HD]);
        let q_dc = dot128(q, &dc_arr);
        let q_norm = (dot128(q, q)).sqrt();

        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(n_pages);
        for p in 0..n_pages {
            let sk = &self.sketches[(p * IKV_N_FULL + fi) * NKV + g];
            let s0 = dot_rot_lm2(&q_rot, &sk.sub_k0, lut);
            let s1 = if sk.valid_count > 32 {
                dot_rot_lm2(&q_rot, &sk.sub_k1, lut)
            } else {
                f32::NEG_INFINITY
            };
            let s_bg = dot_rot_lm2(&q_rot, &sk.bg_k, lut) + 0.15 * q_norm * lut[sk.k_radius as usize];
            let score = q_dc + s0.max(s1).max(s_bg);
            scored.push((p, score));
        }
        let k = top_k.min(n_pages);
        scored.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        scored.truncate(k);
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored
    }

    /// Core parallel page-range Full-KV decoder supporting all 3 codecs (`FP16`, `WHT_KV4`, `WHT_K3V2`).
    /// Reads ONLY overlapping 64-token pages `p_lo = t_start / 64 .. p_hi = t_end.div_ceil(64)` via
    /// `F_NOCACHE pread`, decoding local token `loc in [t_start .. t_end)` into head buffer offset
    /// `(dst_pos0 + (loc - t_start)) * HD`. Returns `(pages_read, disk_bytes_read)`.
    fn decode_full_range_to_heads(
        &self,
        t_start: usize,
        t_end: usize,
        dst_pos0: usize,
        k_heads: &[usize],
        v_heads: &[usize],
    ) -> crate::Result<(usize, u64)> {
        use crate::{CoreError, IkvError};
        let n_toks = self.n_tokens();
        if t_start > t_end || t_end > n_toks {
            return Err(IkvError::TokenRangeOutOfBounds {
                path: self.path.as_str().into(),
                start: t_start,
                end: t_end,
                total: n_toks,
            }
            .into());
        }
        if t_start == t_end {
            return Ok((0, 0));
        }
        debug_assert_eq!(k_heads.len(), IKV_N_FULL * NKV);
        debug_assert_eq!(v_heads.len(), IKV_N_FULL * NKV);

        let p_lo = t_start / IKV_PAGE_TOKS;
        let p_hi = t_end.div_ceil(IKV_PAGE_TOKS);
        let total_pages = p_hi - p_lo;
        let kv_fmt = self.header.kv_format;
        let pair_b = full_pair_bytes(kv_fmt);
        let page_b = self.full_page_bytes();
        let head_b = IKV_PAGE_TOKS * pair_b;
        let slot_b = NKV * head_b;
        let lut = h2f_lut();
        let dc_mean = &self.dc_mean;

        // Bounded streaming buffer: at most STREAM_PAGE_BATCH pages in RAM at once!
        let batch_pages = STREAM_PAGE_BATCH.min(total_pages).max(1);
        let mut io_buf = vec![0u8; batch_pages * page_b];
        let mut bytes_read = 0u64;

        let mut p_cur = p_lo;
        while p_cur < p_hi {
            let n_p = (p_hi - p_cur).min(batch_pages);
            let read_len = n_p * page_b;
            let file_off = self.header.full_pages_off + (p_cur as u64) * (page_b as u64);
            self.file
                .read_exact_at(&mut io_buf[..read_len], file_off)
                .map_err(|e| CoreError::io_context("read cartridge full pages", &self.path, e))?;
            bytes_read += read_len as u64;

            let n_tasks = n_p * IKV_N_FULL * NKV;
            let next = AtomicUsize::new(0);
            let io_ref = &io_buf[..read_len];

            std::thread::scope(|sc| {
                for _ in 0..N_THREADS.min(n_tasks) {
                    sc.spawn(|| {
                        let mut yk = [0.0f32; HD];
                        let mut yv = [0.0f32; HD];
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
                            let tok_p1 = (tok_p0 + IKV_PAGE_TOKS).min(t_end);
                            let loc_a = tok_p0.max(t_start);
                            if loc_a >= tok_p1 {
                                continue;
                            }
                            let pt_start = loc_a - tok_p0;
                            let pt_end = tok_p1 - tok_p0;

                            let head_idx = fi * NKV + g;
                            let dst_k_head = k_heads[head_idx] as *mut u16;
                            let dst_v_head = v_heads[head_idx] as *mut u16;
                            let src_head = &io_ref[lp * page_b + fi * slot_b + g * head_b
                                ..lp * page_b + fi * slot_b + (g + 1) * head_b];

                            if kv_fmt == KV_FMT_FP16 {
                                for t in pt_start..pt_end {
                                    let dst_pos = dst_pos0 + (tok_p0 + t - t_start);
                                    let p_off = t * 512;
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            src_head.as_ptr().add(p_off),
                                            dst_k_head.add(dst_pos * HD) as *mut u8,
                                            256,
                                        );
                                        std::ptr::copy_nonoverlapping(
                                            src_head.as_ptr().add(p_off + 256),
                                            dst_v_head.add(dst_pos * HD) as *mut u8,
                                            256,
                                        );
                                    }
                                }
                            } else {
                                let signs_k = rademacher_signs(false, fi, 0, g);
                                let signs_v = rademacher_signs(false, fi, 1, g);
                                let dc = &dc_mean[head_idx * HD..(head_idx + 1) * HD];
                                for t in pt_start..pt_end {
                                    let dst_pos = dst_pos0 + (tok_p0 + t - t_start);
                                    let p_off = t * pair_b;
                                    if kv_fmt == KV_FMT_WHT_KV4 {
                                        unpack_rot_lm4(&src_head[p_off..p_off + 66], lut, &mut yk);
                                        unpack_rot_lm4(
                                            &src_head[p_off + 66..p_off + 132],
                                            lut,
                                            &mut yv,
                                        );
                                    } else {
                                        unpack_rot_lm3(&src_head[p_off..p_off + 50], lut, &mut yk);
                                        unpack_rot_lm2(
                                            &src_head[p_off + 50..p_off + 84],
                                            lut,
                                            &mut yv,
                                        );
                                    }
                                    let xk = rotate_inv(&yk, &signs_k);
                                    let xv = rotate_inv(&yv, &signs_v);
                                    let dk = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            dst_k_head.add(dst_pos * HD),
                                            HD,
                                        )
                                    };
                                    let dv = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            dst_v_head.add(dst_pos * HD),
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
                    });
                }
            });

            p_cur += n_p;
        }
        Ok((total_pages, bytes_read))
    }

    /// CPU-only page-range Full-KV decoder: decodes `[t_start .. t_end)` into flat FP16 buffers
    /// `(k_f16, v_f16, pages_read, disk_bytes_read)` with layout `[fi * NKV + g][rel_tok][HD]`.
    /// Reads ONLY overlapping 64-token pages via `F_NOCACHE pread`.
    pub fn decode_full_kv_range(
        &self,
        t_start: usize,
        t_end: usize,
    ) -> crate::Result<(Vec<u16>, Vec<u16>, usize, u64)> {
        let n_toks = self.n_tokens();
        if t_start > t_end || t_end > n_toks {
            return Err(crate::IkvError::TokenRangeOutOfBounds {
                path: self.path.as_str().into(),
                start: t_start,
                end: t_end,
                total: n_toks,
            }
            .into());
        }
        let len = t_end - t_start;
        let head_elems = len * HD;
        let total_elems = IKV_N_FULL * NKV * head_elems;
        let mut k_buf = vec![0u16; total_elems];
        let mut v_buf = vec![0u16; total_elems];
        if len == 0 {
            return Ok((k_buf, v_buf, 0, 0));
        }
        let k_base = k_buf.as_mut_ptr() as usize;
        let v_base = v_buf.as_mut_ptr() as usize;
        let mut k_heads = Vec::with_capacity(IKV_N_FULL * NKV);
        let mut v_heads = Vec::with_capacity(IKV_N_FULL * NKV);
        for h in 0..(IKV_N_FULL * NKV) {
            let byte_off = h * head_elems * std::mem::size_of::<u16>();
            k_heads.push(k_base + byte_off);
            v_heads.push(v_base + byte_off);
        }
        let (pages_read, bytes_read) =
            self.decode_full_range_to_heads(t_start, t_end, 0, &k_heads, &v_heads)?;
        Ok((k_buf, v_buf, pages_read, bytes_read))
    }

    /// Fused single-pass CPU Full-KV decoder directly into `KV8` (`[fi * NKV + g][rel_tok][HD/2]`),
    /// reusing caller-owned `k_out`, `v_out`, and `io_buf` across batches and scaling across all
    /// available CPU cores. Eliminates the intermediate FP16 round-trip and per-batch page faults.
    pub fn decode_full_kv_range_kv8_into(
        &self,
        t_start: usize,
        t_end: usize,
        k_out: &mut [u16],
        v_out: &mut [u16],
        io_buf: &mut Vec<u8>,
    ) -> crate::Result<(usize, u64)> {
        use crate::{CoreError, IkvError};
        let n_toks = self.n_tokens();
        if t_start > t_end || t_end > n_toks {
            return Err(IkvError::TokenRangeOutOfBounds {
                path: self.path.as_str().into(),
                start: t_start,
                end: t_end,
                total: n_toks,
            }
            .into());
        }
        let len = t_end - t_start;
        if len == 0 {
            return Ok((0, 0));
        }
        let vw = HD / 2;
        let head_words = len * vw;
        let total_words = IKV_N_FULL * NKV * head_words;
        assert!(k_out.len() >= total_words && v_out.len() >= total_words);

        let p_lo = t_start / IKV_PAGE_TOKS;
        let p_hi = t_end.div_ceil(IKV_PAGE_TOKS);
        let total_pages = p_hi - p_lo;
        let kv_fmt = self.header.kv_format;
        let pair_b = full_pair_bytes(kv_fmt);
        let page_b = self.full_page_bytes();
        let head_b = IKV_PAGE_TOKS * pair_b;
        let slot_b = NKV * head_b;
        let lut = h2f_lut();
        let dc_mean = &self.dc_mean;

        let batch_pages = 64usize.min(total_pages).max(1);
        let need_io = batch_pages * page_b;
        if io_buf.len() < need_io {
            io_buf.resize(need_io, 0);
        }
        let n_threads = std::thread::available_parallelism()
            .map_or(N_THREADS, |n| n.get())
            .max(1);
        let k_base = k_out.as_mut_ptr() as usize;
        let v_base = v_out.as_mut_ptr() as usize;
        let mut bytes_read = 0u64;

        let mut p_cur = p_lo;
        while p_cur < p_hi {
            let n_p = (p_hi - p_cur).min(batch_pages);
            let read_len = n_p * page_b;
            let file_off = self.header.full_pages_off + (p_cur as u64) * (page_b as u64);
            self.file
                .read_exact_at(&mut io_buf[..read_len], file_off)
                .map_err(|e| CoreError::io_context("read cartridge full pages", &self.path, e))?;
            bytes_read += read_len as u64;

            let n_tasks = n_p * IKV_N_FULL * NKV;
            let next = AtomicUsize::new(0);
            let io_ref = &io_buf[..read_len];

            std::thread::scope(|sc| {
                for _ in 0..n_threads.min(n_tasks) {
                    sc.spawn(|| {
                        let mut yk = [0.0f32; HD];
                        let mut yv = [0.0f32; HD];
                        let mut xk_dc = [0.0f32; HD];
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
                            let tok_p1 = (tok_p0 + IKV_PAGE_TOKS).min(t_end);
                            let loc_a = tok_p0.max(t_start);
                            if loc_a >= tok_p1 {
                                continue;
                            }
                            let pt_start = loc_a - tok_p0;
                            let pt_end = tok_p1 - tok_p0;

                            let head_idx = fi * NKV + g;
                            let dst_k_head =
                                (k_base + head_idx * head_words * std::mem::size_of::<u16>())
                                    as *mut u16;
                            let dst_v_head =
                                (v_base + head_idx * head_words * std::mem::size_of::<u16>())
                                    as *mut u16;
                            let src_head = &io_ref[lp * page_b + fi * slot_b + g * head_b
                                ..lp * page_b + fi * slot_b + (g + 1) * head_b];

                            if kv_fmt == KV_FMT_FP16 {
                                for t in pt_start..pt_end {
                                    let dst_pos = tok_p0 + t - t_start;
                                    let p_off = t * 512;
                                    for c in 0..HD {
                                        let kh = u16::from_le_bytes([
                                            src_head[p_off + 2 * c],
                                            src_head[p_off + 2 * c + 1],
                                        ]);
                                        let vh = u16::from_le_bytes([
                                            src_head[p_off + 256 + 2 * c],
                                            src_head[p_off + 256 + 2 * c + 1],
                                        ]);
                                        yk[c] = lut[kh as usize];
                                        yv[c] = lut[vh as usize];
                                    }
                                    let dk = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            dst_k_head.add(dst_pos * vw),
                                            vw,
                                        )
                                    };
                                    let dv = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            dst_v_head.add(dst_pos * vw),
                                            vw,
                                        )
                                    };
                                    encode_f32_row_to_kv8(&yk, dk);
                                    encode_f32_row_to_kv8(&yv, dv);
                                }
                            } else {
                                let signs_k = rademacher_signs(false, fi, 0, g);
                                let signs_v = rademacher_signs(false, fi, 1, g);
                                let dc = &dc_mean[head_idx * HD..(head_idx + 1) * HD];
                                for t in pt_start..pt_end {
                                    let dst_pos = tok_p0 + t - t_start;
                                    let p_off = t * pair_b;
                                    if kv_fmt == KV_FMT_WHT_KV4 {
                                        unpack_rot_lm4(&src_head[p_off..p_off + 66], lut, &mut yk);
                                        unpack_rot_lm4(
                                            &src_head[p_off + 66..p_off + 132],
                                            lut,
                                            &mut yv,
                                        );
                                    } else {
                                        unpack_rot_lm3(&src_head[p_off..p_off + 50], lut, &mut yk);
                                        unpack_rot_lm2(
                                            &src_head[p_off + 50..p_off + 84],
                                            lut,
                                            &mut yv,
                                        );
                                    }
                                    let xk = rotate_inv(&yk, &signs_k);
                                    let xv = rotate_inv(&yv, &signs_v);
                                    for c in 0..HD {
                                        xk_dc[c] = xk[c] + dc[c];
                                    }
                                    let dk = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            dst_k_head.add(dst_pos * vw),
                                            vw,
                                        )
                                    };
                                    let dv = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            dst_v_head.add(dst_pos * vw),
                                            vw,
                                        )
                                    };
                                    encode_f32_row_to_kv8(&xk_dc, dk);
                                    encode_f32_row_to_kv8(&xv, dv);
                                }
                            }
                        }
                    });
                }
            });

            p_cur += n_p;
        }
        Ok((total_pages, bytes_read))
    }
}

#[inline]
fn kv8_scale(code: u32) -> f32 {
    let bits = (((code >> 3) + 110) << 23) | ((code & 7) << 20);
    f32::from_bits(bits)
}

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

#[inline]
fn kv8_quant(value: f32, inv_s: f32, code: u32, lane: usize) -> i8 {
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
    let y = (value * inv_s).clamp(-limit, limit);
    let q = if lane < 8 {
        2.0 * ((y - bit as f32) * 0.5).round_ties_even() + bit as f32
    } else {
        y.round_ties_even()
    };
    q.clamp(-limit, limit) as i8
}

#[inline]
fn encode_f32_row_to_kv8(vals: &[f32; HD], dst: &mut [u16]) {
    let mut max_abs = 0.0f32;
    for &v in vals.iter() {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let code = kv8_scale_code(max_abs);
    let inv_s = 1.0f32 / kv8_scale(code);
    for j in 0..(HD / 2) {
        let b0 = kv8_quant(vals[2 * j], inv_s, code, 2 * j) as u8;
        let b1 = kv8_quant(vals[2 * j + 1], inv_s, code, 2 * j + 1) as u8;
        dst[j] = u16::from_le_bytes([b0, b1]);
    }
}

// =============================================================================
// Input File / Directory Collector
// =============================================================================

const SKIP_DIRS: &[&str] = &[
    "target",
    "node_modules",
    "dist",
    "build",
    "__pycache__",
    "venv",
    ".venv",
    ".git",
];

const BINARY_EXTS: &[&str] = &[
    "gguf", "ikv", "imsa", "ilora", "bin", "o", "a", "so", "dylib", "dll", "exe", "wasm", "png",
    "jpg", "jpeg", "gif", "webp", "ico", "bmp", "pdf", "zip", "tar", "gz", "bz2", "xz", "zst",
    "7z", "mp3", "mp4", "mov", "avi", "wav", "flac", "ttf", "otf", "woff", "woff2", "pyc", "class",
];

fn is_skipped_ext(p: &Path) -> bool {
    let Some(ext) = p.extension().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    BINARY_EXTS.iter().any(|&e| e == lower)
}

fn walk_dir_sorted(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) -> crate::Result<()> {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| crate::CoreError::io_context("read directory", dir, e))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .collect();
    entries.sort();
    for path in entries {
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        if path.is_dir() {
            if SKIP_DIRS.iter().any(|&d| d == name) {
                continue;
            }
            walk_dir_sorted(root, &path, out)?;
        } else if path.is_file() && !is_skipped_ext(&path) {
            out.push(path);
        }
    }
    Ok(())
}

/// Read a single file or recursively concatenate a directory of text/code files into canonical
/// `// === FILE: <relpath> ===\n...` document framing. Returns `(doc_text, source_name, n_files, raw_bytes)`.
pub fn collect_input_document(input_path: &str) -> crate::Result<(String, String, usize, usize)> {
    use crate::{CoreError, IkvError};
    let p = Path::new(input_path);
    if !p.exists() {
        return Err(IkvError::InputNotFound {
            path: input_path.into(),
        }
        .into());
    }
    let mut doc = String::new();
    let mut n_files = 0usize;
    if p.is_file() {
        let bytes =
            std::fs::read(p).map_err(|e| CoreError::io_context("read input file", p, e))?;
        let probe = &bytes[..bytes.len().min(8192)];
        if probe.contains(&0) {
            return Err(IkvError::BinaryInput {
                path: input_path.into(),
            }
            .into());
        }
        let text = String::from_utf8(bytes).map_err(|_| IkvError::NonUtf8Input {
            path: input_path.into(),
        })?;
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(input_path)
            .to_string();
        doc.push_str(&format!("// === FILE: {name} ===\n"));
        doc.push_str(&text);
        if !doc.ends_with('\n') {
            doc.push('\n');
        }
        doc.push('\n');
        n_files = 1;
        let raw_len = doc.len();
        Ok((doc, name, n_files, raw_len))
    } else if p.is_dir() {
        let mut files = Vec::new();
        walk_dir_sorted(p, p, &mut files)?;
        for f in &files {
            let Ok(bytes) = std::fs::read(f) else {
                continue;
            };
            let probe = &bytes[..bytes.len().min(8192)];
            if probe.contains(&0) {
                continue;
            }
            let Ok(text) = String::from_utf8(bytes) else {
                continue;
            };
            let rel = f
                .strip_prefix(p)
                .unwrap_or(f)
                .to_string_lossy()
                .replace('\\', "/");
            doc.push_str(&format!("// === FILE: {rel} ===\n"));
            doc.push_str(&text);
            if !doc.ends_with('\n') {
                doc.push('\n');
            }
            doc.push('\n');
            n_files += 1;
        }
        if n_files == 0 {
            return Err(IkvError::NoTextFilesFound {
                path: input_path.into(),
            }
            .into());
        }
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(input_path)
            .to_string();
        let raw_len = doc.len();
        Ok((doc, name, n_files, raw_len))
    } else {
        Err(IkvError::UnsupportedInputPath {
            path: input_path.into(),
        }
        .into())
    }
}

// =============================================================================
// Prefill & Streaming `.ikv` Cartridge Compiler
// =============================================================================

pub fn write_pad_to_4k<W: Write>(w: &mut W, cur: &mut u64) -> crate::Result<()> {
    let aligned = align_up(*cur, IKV_ALIGN);
    let pad = (aligned - *cur) as usize;
    if pad > 0 {
        static ZEROS: [u8; 4096] = [0u8; 4096];
        w.write_all(&ZEROS[..pad])?;
        *cur = aligned;
    }
    Ok(())
}


/// Compile an independent file behind the canonical sink; only the file rows are archived.


/// Cooperative preemptible cartridge packer used by the idle-time background shadow compiler.
/// Prefills in `chunk_toks` chunks (e.g. 256 tokens), checking `should_preempt` before every GPU
/// chunk and every disk streaming batch. If preempted mid-file, cleanly deletes any partial temp
/// file, releases batch scratch, restores `eng.tail`, and returns `Ok(PackOutcome::Preempted)`.


// =============================================================================
// Multi-File `.ikv` Stitching Engine
// =============================================================================

/// Mount & stitch `cartridges` sequentially starting at global position `start_pos` in `eng`.
/// Assumes `eng.reserve(final_total_ctx, false)` has ALREADY been called so `swa_cap` never resizes mid-stitch!

/// Mount a single `.ikv` cartridge directly into a live `Kv256kPool` session at `sess.pos`
/// (supports arbitrary non-page-aligned `sess.pos` from `0` up to `256K+`!).
/// Uses `eng` ONLY as transient single-file scratch and shrinks `eng`'s dense KV right after!

// =============================================================================
// Hybrid `.ikv` Range-Slicing (Sub-Cartridge Token Mapper & Dense/Sparse Stitchers)
// =============================================================================

/// Exact mapping of a byte span inside a cartridge's token sequence to the maximal
/// wholly-contained token slice `[t_start, t_end)` plus any partial boundary UTF-8 text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MappedTokenSlice {
    pub t_start: usize,     // inclusive token index in cart.tokens()
    pub t_end: usize,       // exclusive token index in cart.tokens()
    pub lead_text: String,  // any partial bytes before t_start (usually empty)
    pub trail_text: String, // any partial bytes after t_end (usually empty)
}

/// Map `[byte_start, byte_end)` inside decoded `tokens` to
/// `[t_start, t_end)` plus `lead_text` / `trail_text`, verifying exact byte-for-byte equality
/// (`lead_text + decoded[t_start..t_end] + trail_text == expected_slice`).
/// Returns `None` on any mismatch or invalid UTF-8 boundary so callers safely fall back to raw text.
pub(crate) fn map_byte_span_to_tokens(
    tokens: &[u32],
    tk: &Tokenizer,
    byte_start: usize,
    byte_end: usize,
    expected_slice: &str,
) -> Option<MappedTokenSlice> {
    if byte_start > byte_end || (byte_end - byte_start) != expected_slice.len() {
        return None;
    }
    if byte_start == byte_end {
        return Some(MappedTokenSlice {
            t_start: 0,
            t_end: 0,
            lead_text: String::new(),
            trail_text: String::new(),
        });
    }

    let mut cur = 0usize;
    let mut t_start: Option<usize> = None;
    let mut t_end = 0usize;
    let mut lead_bytes: Vec<u8> = Vec::new();
    let mut trail_bytes: Vec<u8> = Vec::new();

    for (idx, &tok) in tokens.iter().enumerate() {
        let tb = tk.decode_bytes(tok);
        let tok_start = cur;
        let tok_end = cur + tb.len();
        cur = tok_end;

        if tok_end <= byte_start {
            continue;
        }
        if tok_start >= byte_end {
            break;
        }

        let start = tok_start.max(byte_start);
        let end = tok_end.min(byte_end);
        let overlap = &tb[start - tok_start..end - tok_start];
        if overlap != &expected_slice.as_bytes()[start - byte_start..end - byte_start] {
            return None;
        }

        if tok_start == start && tok_end == end {
            if tb.is_empty() && t_start.is_none() {
                continue;
            }
            if t_start.is_none() {
                t_start = Some(idx);
            }
            t_end = idx + 1;
        } else if t_start.is_none() {
            lead_bytes.extend_from_slice(overlap);
        } else {
            trail_bytes.extend_from_slice(overlap);
        }
    }
    if cur < byte_end {
        return None;
    }

    let (mut ts, mut te) = match t_start {
        Some(s) => (s, t_end),
        None => (0, 0),
    };

    // Handle byte-level BPE multi-byte UTF-8 splits across straddling boundaries cleanly.
    let mut absorbed = 0usize;
    while std::str::from_utf8(&lead_bytes).is_err() && ts < te && absorbed < 4 {
        lead_bytes.extend_from_slice(tk.decode_bytes(tokens[ts]));
        ts += 1;
        absorbed += 1;
    }
    absorbed = 0;
    while std::str::from_utf8(&trail_bytes).is_err() && ts < te && absorbed < 4 {
        te -= 1;
        trail_bytes.splice(..0, tk.decode_bytes(tokens[te]).iter().copied());
        absorbed += 1;
    }
    if ts == te {
        if std::str::from_utf8(&lead_bytes).is_err() || std::str::from_utf8(&trail_bytes).is_err() {
            lead_bytes.extend_from_slice(&trail_bytes);
            trail_bytes.clear();
        }
        ts = 0;
        te = 0;
    }

    let lead_text = String::from_utf8(lead_bytes).ok()?;
    let trail_text = String::from_utf8(trail_bytes).ok()?;

    Some(MappedTokenSlice {
        t_start: ts,
        t_end: te,
        lead_text,
        trail_text,
    })
}

/// Map `file_text[byte_start..byte_end]` against pre-loaded cartridge `tokens`, accounting for
/// `format_file_document(rel_path, &file_text)`'s `"// === FILE: {rel_path} ===\n"` header.
pub fn map_file_byte_span_in_tokens(
    tokens: &[u32],
    tk: &Tokenizer,
    rel_path: &str,
    file_text: &str,
    byte_start: usize,
    byte_end: usize,
) -> Option<MappedTokenSlice> {
    let expected = file_text.get(byte_start..byte_end)?;
    let hdr_len = format!("// === FILE: {rel_path} ===\n").len();
    map_byte_span_to_tokens(
        tokens,
        tk,
        hdr_len + byte_start,
        hdr_len + byte_end,
        expected,
    )
}

/// Convenience wrapper reading `cart`'s token table and mapping raw `file_text[byte_start..byte_end]`.
pub fn map_file_byte_span_to_ikv_tokens(
    cart: &MountedIkv,
    tk: &Tokenizer,
    rel_path: &str,
    file_text: &str,
    byte_start: usize,
    byte_end: usize,
) -> Option<MappedTokenSlice> {
    let tokens = cart.read_all_tokens().ok()?;
    map_file_byte_span_in_tokens(&tokens, tk, rel_path, file_text, byte_start, byte_end)
}

#[derive(Clone, Debug)]
pub struct SliceStitchStats {
    pub stitched_tokens: usize,
    #[allow(dead_code)]
    pub pages_read: usize,
    pub disk_bytes_read: u64,
    #[allow(dead_code)]
    pub loaded_eof_swa_and_cs: bool,
    pub stitch_ms: f64,
    pub end_pos: usize,
}

/// Stitch sub-cartridge slice `cart[t_start..t_end)` directly into Dense `eng.kv_full` at
/// `[pos .. pos + (t_end - t_start))`, reading ONLY overlapping 64-token pages via `pread`.
///
/// - When `load_eof_swa_and_cs` is `true` (only valid when `t_end == cart.n_tokens()` and
///   either `t_end - t_start >= EXT` or `t_start == 0`), also mounts `swa_tail` and `cs_tail`.
/// - When `load_eof_swa_and_cs` is `false`, writes Full KV only and zeroes `eng.cs` so a
///   subsequent `>= EXT` prefill tail refreshes SWA + `cs` cleanly.

/// Stitch sub-cartridge slice `cart[t_start..t_end)` directly into a live `Kv256kPool` session
/// at `[sess.pos .. sess.pos + (t_end - t_start))` (supports arbitrary non-page-aligned `t_start`
/// AND arbitrary non-page-aligned `sess.pos`, updating all touched page summaries/sketches!).
/// Uses `eng` ONLY as transient slice-sized scratch and immediately calls `eng.shrink_kv()`.

// =============================================================================
// Public Entry Point 0: `inspect_ikv` (CPU-only `< 1 ms` 4 KiB header inspection)
// =============================================================================

/// Read only the 4 KiB header of an `.ikv` cartridge (`F_NOCACHE`) and print format,
/// token/page geometry, content hash, all 6 aligned sections, and compression stats in `< 1 ms`
/// without loading the GGUF model or touching the GPU.
pub fn inspect_ikv(path: &str) -> crate::Result<()> {
    use crate::{CoreError, IkvError};
    let t0 = Instant::now();
    let file = File::open(path).map_err(|e| CoreError::io_context("open cartridge", path, e))?;
    let file_bytes = file
        .metadata()
        .map_err(|e| CoreError::io_context("stat cartridge", path, e))?
        .len();
    #[cfg(target_os = "macos")]
    unsafe {
        libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
    }
    if file_bytes < IKV_ALIGN {
        return Err(IkvError::FileTooSmall {
            path: path.into(),
            bytes: file_bytes,
        }
        .into());
    }
    let mut hdr_buf = vec![0u8; IKV_ALIGN as usize];
    file.read_exact_at(&mut hdr_buf, 0)
        .map_err(|e| CoreError::io_context("read cartridge header", path, e))?;
    let h = IkvHeader::deserialize(&hdr_buf)?;
    h.validate_sections(file_bytes)?;
    let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;

    let n_pages = h.n_pages();
    let pair_bytes = full_pair_bytes(h.kv_format);
    let page_bytes = full_page_stride_bytes(
        h.kv_format,
        h.n_full_slots as usize,
        h.nkv as usize,
        h.page_toks as usize,
    );

    let mut flag_names: Vec<&str> = Vec::new();
    if (h.flags & IKV_FLAG_CS_FP32) != 0 {
        flag_names.push("CS_FP32");
    }
    if (h.flags & IKV_FLAG_PREFIX_CONDITIONED) != 0 {
        flag_names.push("PREFIX_CONDITIONED");
    }
    if (h.flags & IKV_FLAG_SWA_TIERED) != 0 {
        flag_names.push("SWA_TIERED");
    }
    let flags_str = if flag_names.is_empty() {
        "none".to_string()
    } else {
        flag_names.join(" | ")
    };

    let kv_pair_fp16 = 2u64 * (h.nkv as u64) * (h.hd as u64) * 2;
    let total_slots = (h.n_full_slots as u64) + (h.n_swa_slots as u64);
    let raw_fp16_bytes = ((h.n_full_slots as u64) * h.n_tokens
        + (h.n_swa_slots as u64) * (h.swa_tail_len as u64))
        * kv_pair_fp16
        + total_slots * (NCH as u64) * 3 * 4;
    let compr = raw_fp16_bytes as f64 / file_bytes.max(1) as f64;
    let bytes_per_tok = file_bytes as f64 / h.n_tokens.max(1) as f64;
    let full_bytes_per_tok = h.full_pages_len as f64 / h.n_tokens.max(1) as f64;
    let ram_mount_bytes = h.dc_mean_len + h.page_sketch_len + h.swa_tail_len_bytes + h.cs_tail_len;

    let fmt_sz = |b: u64| -> String {
        if b >= (1u64 << 30) {
            format!("{:.2} GiB", b as f64 / (1u64 << 30) as f64)
        } else if b >= (1u64 << 20) {
            format!("{:.2} MiB", b as f64 / (1u64 << 20) as f64)
        } else {
            format!("{:.1} KiB", b as f64 / 1024.0)
        }
    };

    println!("File        : {path}");
    println!("Source      : {}", h.source_name);
    println!(
        "Format      : IKV{} | codec {} ({} B/pair, {} KiB/page) | flags: {flags_str}",
        h.version,
        kv_fmt_name(h.kv_format),
        pair_bytes,
        page_bytes / 1024
    );
    println!(
        "Tokens      : {} tokens ({} pages x {} tok) | SWA tail: {} tok | vocab: {}",
        h.n_tokens, n_pages, h.page_toks, h.swa_tail_len, h.model_vocab
    );
    println!(
        "Geometry    : {} Full + {} SWA slots | {} KV heads x {} dim",
        h.n_full_slots, h.n_swa_slots, h.nkv, h.hd
    );
    println!("Content Hash: 0x{:016x}", h.content_hash);
    println!(
        "Compression : {} ({} B) vs {} raw FP16 ({:.2}x smaller | {:.1} KiB/tok total, {:.2} KiB/tok FullKV)",
        fmt_sz(file_bytes),
        file_bytes,
        fmt_sz(raw_fp16_bytes),
        compr,
        bytes_per_tok / 1024.0,
        full_bytes_per_tok / 1024.0
    );
    println!(
        "RAM Mount   : {} (DC means + sketches + SWA tail + conv state; FullKV pages stay on NVMe)",
        fmt_sz(ram_mount_bytes)
    );
    println!("Sections (4096-byte aligned):");
    for (name, off, len) in [
        ("tokens", h.tokens_off, h.tokens_len),
        ("dc_mean", h.dc_mean_off, h.dc_mean_len),
        ("full_pages", h.full_pages_off, h.full_pages_len),
        ("page_sketch", h.page_sketch_off, h.page_sketch_len),
        ("swa_tail", h.swa_tail_off, h.swa_tail_len_bytes),
        ("cs_tail", h.cs_tail_off, h.cs_tail_len),
    ] {
        println!(
            "  {name:<12}: off 0x{off:010x} | len {:>12} B ({:>10})",
            len,
            fmt_sz(len)
        );
    }
    println!("Inspected   : {:.2} ms (4 KiB header read only)", elapsed_us / 1e3);
    Ok(())
}

// =============================================================================
// Public Entry Point 1: `run_kv_pack`
// =============================================================================

/// Pre-process a single file or directory of text/code files into a versioned `.ikv` binary cartridge.
///
/// `kv_bits`:
/// - `16`: exact archival `FP16` (`512 B` / K+V pair)
/// - `4` : `WHT_KV4` 4-bit Lloyd-Max + per-head DC key mean (`132 B` / pair, `3.88x`)
/// - `3` (default): `WHT_K3V2` 3-bit DC-centered K + 2-bit V Lloyd-Max (`84 B` / pair, `6.10x`)

// =============================================================================
// Public Entry Point 2: `run_kv_read`
// =============================================================================

/// Instant multi-file `.ikv` reader: prefills ONLY the short `system_prompt`, mounts & stitches all
/// `ikv_paths` directly into `Engine`'s KV cache, optionally refreshes boundary seams, prefills
/// ONLY `question`, and streams the generated answer live to stdout.

// =============================================================================
// Public Entry Point 3: `run_kv_pack_check` (Rigorous Empirical Verification)
// =============================================================================

pub struct TempFileGuard {
    paths: Vec<String>,
}

impl TempFileGuard {
    pub fn new() -> Self {
        Self { paths: Vec::new() }
    }
    pub fn track(&mut self, path: String) -> String {
        self.paths.push(path.clone());
        path
    }
}

impl Default for TempFileGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        for p in &self.paths {
            let _ = std::fs::remove_file(p);
        }
    }
}

// =============================================================================
// CPU-Only Unit Tests for Sub-Cartridge Token Mapping & Page-Range KV Decoding
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_span_maps_with_real_tokenizer_and_rejects_changed_bytes() {
        // Metadata-only GGUF: GPT-2 byte alphabet and merges for abc, def and ghi.
        let g = crate::gguf::Gguf::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/ikv/fixtures/span-tokenizer.gguf"
        ))
        .unwrap();
        let tk = Tokenizer::load(&g);
        let name = "demo.txt";
        let text = "abcdefghi\n";
        let tokens = tk.encode(&format_file_document(name, text), false);
        let m = map_file_byte_span_in_tokens(&tokens, &tk, name, text, 1, 8).unwrap();
        assert_eq!(m.lead_text, "bc");
        assert_eq!(m.trail_text, "gh");
        assert_eq!(&tokens[m.t_start..m.t_end], tk.encode("def", false));
        assert!(map_file_byte_span_in_tokens(&tokens, &tk, name, "abcDefghi\n", 1, 8).is_none());
        assert!(map_file_byte_span_in_tokens(&tokens, &tk, name, text, 1, 50).is_none());

        let exact = map_file_byte_span_in_tokens(&tokens, &tk, name, text, 0, 6).unwrap();
        assert!(exact.lead_text.is_empty() && exact.trail_text.is_empty());
        assert_eq!(
            &tokens[exact.t_start..exact.t_end],
            tk.encode("abcdef", false)
        );
        let fragments = map_file_byte_span_in_tokens(&tokens, &tk, name, text, 2, 5).unwrap();
        assert_eq!((fragments.t_start, fragments.t_end), (0, 0));
        assert_eq!(fragments.lead_text, "cde");
        assert!(fragments.trail_text.is_empty());

        // The first byte of ⚡ shares a token with !, outside the requested span.
        let text = "!⚡ghi\n";
        assert!(tk
            .encode(text, false)
            .iter()
            .any(|&id| tk.decode_bytes(id) == b"!\xe2"));
        let tokens = tk.encode(&format_file_document(name, text), false);
        let unicode = map_file_byte_span_in_tokens(&tokens, &tk, name, text, 1, 7).unwrap();
        assert_eq!(unicode.lead_text, "⚡");
        assert_eq!(
            &tokens[unicode.t_start..unicode.t_end],
            tk.encode("ghi", false)
        );
        assert!(unicode.trail_text.is_empty());
    }

    /// Construct a valid spec-compliant `IKV1` cartridge on disk purely on CPU (ZERO GPU!)
    /// for any of the 3 codecs (`KV_FMT_FP16`, `KV_FMT_WHT_KV4`, `KV_FMT_WHT_K3V2`).
    fn write_synthetic_ikv(
        path: &Path,
        kv_format: u32,
        tokens: &[u32],
        dc_mean_f32: &[f32],
        k_fp16: &[u16], // [IKV_N_FULL * NKV][n_tokens][HD]
        v_fp16: &[u16], // [IKV_N_FULL * NKV][n_tokens][HD]
    ) {
        let n_toks = tokens.len();
        let n_pages = n_toks.div_ceil(IKV_PAGE_TOKS);
        let pair_b = full_pair_bytes(kv_format);
        let page_b = full_page_stride_bytes(kv_format, IKV_N_FULL, NKV, IKV_PAGE_TOKS);
        let head_b = IKV_PAGE_TOKS * pair_b;
        let slot_b = NKV * head_b;
        let lut = h2f_lut();

        let source_name = "synthetic_test.rs";
        let hdr_bytes = align_up((FIXED_HEADER_BYTES + source_name.len()) as u64, IKV_ALIGN);
        let tokens_off = hdr_bytes;
        let tokens_len = (n_toks * 4) as u64;
        let dc_mean_off = align_up(tokens_off + tokens_len, IKV_ALIGN);
        let dc_mean_len = (IKV_N_FULL * NKV * HD * 2) as u64;
        let full_pages_off = align_up(dc_mean_off + dc_mean_len, IKV_ALIGN);
        let full_pages_len = (n_pages * page_b) as u64;
        let page_sketch_off = align_up(full_pages_off + full_pages_len, IKV_ALIGN);
        let page_sketch_len = (n_pages * IKV_N_FULL * NKV * IKV_PAGE_SKETCH_BYTES) as u64;
        let swa_tail_off = align_up(page_sketch_off + page_sketch_len, IKV_ALIGN);
        let swa_tail_len_bytes = 0u64;
        let cs_tail_off = align_up(swa_tail_off + swa_tail_len_bytes, IKV_ALIGN);
        let cs_tail_len = 0u64;

        let header = IkvHeader {
            magic: IKV_MAGIC,
            version: IKV_VERSION,
            flags: 0,
            kv_format,
            n_tokens: n_toks as u64,
            swa_tail_len: 0,
            n_full_slots: IKV_N_FULL as u32,
            n_swa_slots: IKV_N_SWA as u32,
            nkv: NKV as u32,
            hd: HD as u32,
            page_toks: IKV_PAGE_TOKS as u32,
            content_hash: 0xDEAD_BEEF_CAFE_0001,
            model_vocab: 200_000,
            source_name_len: source_name.len() as u32,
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
            source_name: source_name.to_string(),
        };

        let mut f = File::create(path).expect("create synthetic ikv");
        let mut pos = 0u64;

        let hdr_page = header.serialize_page();
        f.write_all(&hdr_page).unwrap();
        pos += hdr_page.len() as u64;

        for &t in tokens {
            f.write_all(&t.to_le_bytes()).unwrap();
        }
        pos += tokens_len;
        write_pad_to_4k(&mut f, &mut pos).unwrap();

        // Store quantized FP16 dc_mean and use exact quantized dc_mean during encode (matching packer!)
        let mut dc_q = vec![0.0f32; IKV_N_FULL * NKV * HD];
        for i in 0..dc_q.len() {
            let h = if kv_format == KV_FMT_FP16 {
                0u16
            } else {
                f32_to_f16(dc_mean_f32[i])
            };
            f.write_all(&h.to_le_bytes()).unwrap();
            dc_q[i] = lut[h as usize];
        }
        pos += dc_mean_len;
        write_pad_to_4k(&mut f, &mut pos).unwrap();

        let mut page_buf = vec![0u8; page_b];
        for p in 0..n_pages {
            page_buf.fill(0);
            let tok_p0 = p * IKV_PAGE_TOKS;
            let valid = (n_toks - tok_p0).min(IKV_PAGE_TOKS);
            for fi in 0..IKV_N_FULL {
                for g in 0..NKV {
                    let h_idx = fi * NKV + g;
                    let signs_k = rademacher_signs(false, fi, 0, g);
                    let signs_v = rademacher_signs(false, fi, 1, g);
                    let dc = &dc_q[h_idx * HD..(h_idx + 1) * HD];
                    let dst_head =
                        &mut page_buf[fi * slot_b + g * head_b..fi * slot_b + (g + 1) * head_b];
                    let mut xk = [0.0f32; HD];
                    let mut xv = [0.0f32; HD];
                    for t in 0..valid {
                        let tok_i = tok_p0 + t;
                        let base = (h_idx * n_toks + tok_i) * HD;
                        let kr = &k_fp16[base..base + HD];
                        let vr = &v_fp16[base..base + HD];
                        let p_off = t * pair_b;
                        if kv_format == KV_FMT_FP16 {
                            for c in 0..HD {
                                let kb = kr[c].to_le_bytes();
                                let vb = vr[c].to_le_bytes();
                                dst_head[p_off + c * 2] = kb[0];
                                dst_head[p_off + c * 2 + 1] = kb[1];
                                dst_head[p_off + 256 + c * 2] = vb[0];
                                dst_head[p_off + 256 + c * 2 + 1] = vb[1];
                            }
                        } else {
                            for c in 0..HD {
                                xk[c] = lut[kr[c] as usize] - dc[c];
                                xv[c] = lut[vr[c] as usize];
                            }
                            let yk = rotate_fwd(&xk, &signs_k);
                            let yv = rotate_fwd(&xv, &signs_v);
                            if kv_format == KV_FMT_WHT_KV4 {
                                pack_rot_lm4(&yk, &mut dst_head[p_off..p_off + 66]);
                                pack_rot_lm4(&yv, &mut dst_head[p_off + 66..p_off + 132]);
                            } else {
                                pack_rot_lm3(&yk, &mut dst_head[p_off..p_off + 50]);
                                pack_rot_lm2(&yv, &mut dst_head[p_off + 50..p_off + 84]);
                            }
                        }
                    }
                }
            }
            f.write_all(&page_buf).unwrap();
            pos += page_b as u64;
        }
        write_pad_to_4k(&mut f, &mut pos).unwrap();

        let zero_sk = vec![0u8; page_sketch_len as usize];
        f.write_all(&zero_sk).unwrap();
        pos += page_sketch_len;
        write_pad_to_4k(&mut f, &mut pos).unwrap();
        f.flush().unwrap();
    }

    #[test]
    fn test_ikv_subrange_full_kv_decode_fp16_kv4_k3v2() {
        let n_toks = 210usize; // 4 pages: 64 + 64 + 64 + 18 (tests full + partial last page!)
        let tokens: Vec<u32> = (0..n_toks).map(|i| 1000 + (i as u32) * 7).collect();
        let n_heads = IKV_N_FULL * NKV;

        // Deterministic non-trivial FP16 K/V + DC key mean patterns
        let mut dc_mean = vec![0.0f32; n_heads * HD];
        for h in 0..n_heads {
            for c in 0..HD {
                dc_mean[h * HD + c] = (((h * 31 + c * 17) % 100) as f32 - 50.0) * 0.025;
            }
        }
        let mut k_fp16 = vec![0u16; n_heads * n_toks * HD];
        let mut v_fp16 = vec![0u16; n_heads * n_toks * HD];
        for h in 0..n_heads {
            for t in 0..n_toks {
                for c in 0..HD {
                    let seed = ((h * 131 + t * 977 + c * 37) % 2001) as f32 - 1000.0;
                    let kv = dc_mean[h * HD + c] + seed * 0.002;
                    let vv = (((h * 53 + t * 419 + c * 13) % 1601) as f32 - 800.0) * 0.002;
                    let idx = (h * n_toks + t) * HD + c;
                    k_fp16[idx] = f32_to_f16(kv);
                    v_fp16[idx] = f32_to_f16(vv);
                }
            }
        }

        let mut tmp_guard = TempFileGuard::new();
        let pid = std::process::id();

        for &kv_fmt in &[KV_FMT_FP16, KV_FMT_WHT_KV4, KV_FMT_WHT_K3V2] {
            let p_str = tmp_guard.track(
                std::env::temp_dir()
                    .join(format!("inkling_subrange_test_{pid}_fmt{kv_fmt}.ikv"))
                    .to_string_lossy()
                    .to_string(),
            );
            write_synthetic_ikv(
                Path::new(&p_str),
                kv_fmt,
                &tokens,
                &dc_mean,
                &k_fp16,
                &v_fp16,
            );

            let cart = MountedIkv::open(&p_str).expect("open synthetic ikv");
            assert_eq!(cart.n_tokens(), n_toks);
            let page_b = cart.full_page_bytes() as u64;

            // Full-cartridge decode reference
            let (full_k, full_v, full_pages, full_bytes) =
                cart.decode_full_kv_range(0, n_toks).expect("full decode");
            assert_eq!(full_pages, 4);
            assert_eq!(full_bytes, 4 * page_b);
            if kv_fmt == KV_FMT_FP16 {
                assert_eq!(full_k, k_fp16, "FP16 K must roundtrip bit-for-bit");
                assert_eq!(full_v, v_fp16, "FP16 V must roundtrip bit-for-bit");
            }

            // Test non-page-aligned subranges spanning 1, 2, and 3 pages (including partial last page)
            let ranges = [
                (17usize, 53usize, 1usize),  // interior of page 0 only
                (63, 65, 2),                 // straddles page 0 -> page 1 boundary
                (50, 140, 3),                // pages 0, 1, 2 (page 3 NOT read!)
                (77, 203, 3),                // pages 1, 2, 3 (page 0 NOT read!)
                (128, 210, 2),               // exact EOF tail: pages 2, 3
                (195, 210, 1),               // partial last page 3 only
            ];

            for (ts, te, expected_pages) in ranges {
                let (sk, sv, pages_read, bytes_read) = cart
                    .decode_full_kv_range(ts, te)
                    .expect("subrange decode");
                assert_eq!(
                    pages_read, expected_pages,
                    "fmt={kv_fmt} range [{ts}..{te}) must read ONLY {expected_pages} pages"
                );
                assert_eq!(bytes_read, expected_pages as u64 * page_b);

                // Verify bit-for-bit equality against full-cartridge decode at EVERY (h, t, c)!
                let len = te - ts;
                for h in 0..n_heads {
                    for rt in 0..len {
                        let sub_off = (h * len + rt) * HD;
                        let full_off = (h * n_toks + (ts + rt)) * HD;
                        assert_eq!(
                            &sk[sub_off..sub_off + HD],
                            &full_k[full_off..full_off + HD],
                            "K mismatch fmt={kv_fmt} range=[{ts}..{te}) head={h} rel_t={rt}"
                        );
                        assert_eq!(
                            &sv[sub_off..sub_off + HD],
                            &full_v[full_off..full_off + HD],
                            "V mismatch fmt={kv_fmt} range=[{ts}..{te}) head={h} rel_t={rt}"
                        );
                    }
                }

                // Verify token subrange reader too
                let sub_toks = cart.read_tokens_range(ts, te).expect("read_tokens_range");
                assert_eq!(sub_toks, &tokens[ts..te]);
            }
        }
    }
}

pub mod slice;

