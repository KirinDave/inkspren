//! The Inkling 2 Mini vision tower and projector in pure Rust, on `f32`.
//!
//! The graph is the pinned `inkling2v` projector of llama.cpp `b80ec40d`
//! (`tools/mtmd/models/inkling2v.cpp` over `mtmd-graph.cpp`), which this module
//! follows op for op: the 20x20x3 patch convolution, the bilinearly resized
//! learned position table, the prepended class row, `pre_ln`, 23 transformer
//! blocks (fused QKV + axial RoPE, non-causal softmax attention with layer
//! scale, GELU-of-erf MLP), the 2x2 spatial merge and the two-layer MLP
//! projector that emits the 2304-wide residual rows.
//!
//! References kept open while writing this, with the numerics cross-checked
//! between all three:
//! - llama.cpp `b80ec40d` `tools/mtmd` — the graph and the `inkling2v`
//!   preprocessor contract (the caller owns it: padded, `-1`-padded,
//!   `(pix - 127.5) / 127.5`-normalized interleaved RGB handed to [`encode`]).
//! - nib `930d82ba` `src/vision_encoder.cpp` + `src/kernels_vision.hip`
//!   (Apache-2.0) — a native encoder verified against the same checkpoint; the
//!   patch-flattening order, position-tap weights, RoPE table and merge layout
//!   below agree with its kernels.
//! - inky-nagaya `ba4e3acd` `crates/nagaya-mk-inkling2-bmg/src/host/vision.rs`
//!   (MIT) — an independent Rust port of the transformers reference; its
//!   position-tap formulation and the f64 mean/variance of its layer norm were
//!   adopted here (its merge-block patch ordering was not: this module keeps
//!   the row-major patch scan of the mtmd graph so the merge gathers).
//!
//! Numerics that matter for oracle parity, all pinned from the ggml CPU ops the
//! pinned mtmd build runs: linear layers widen the F16 weights exactly (the
//! F16 CPU `vec_dot` takes F32 activations), while the flash-attention path
//! the CPU backend selects rounds attention K and V — not Q — through F16
//! (round to nearest even, matching F16C). Layer norms accumulate their mean
//! and variance in `f64`, as ggml does. The softmax scale `1/8` multiplies the
//! dot product, and the blocked softmax is the standard flash recurrence.

use gemm::{gemm, Parallelism};
use rayon::prelude::*;

use super::weights::{Linear, Norm, Weights};

/// Patch side of the vision tower, in pixels.
pub(super) const PATCH: usize = 20;
/// Width of every tower row.
pub(super) const WIDTH: usize = 1024;
/// Attention heads of the tower, each `HEAD_DIM` wide.
const HEADS: usize = 16;
const HEAD_DIM: usize = 64;
/// Inner width of each block's MLP.
const FFN: usize = 4096;
/// Width of one projected row: the Inkling 2 Mini residual width.
pub(super) const LATENT_WIDTH: usize = 2304;
/// Spatial merge side: 2x2 patches become one projected row.
const MERGE: usize = 2;
/// Side of the learned position table (`image_size / PATCH`).
const POS_GRID: usize = 32;
/// Patch-flattened input width of the patch embedding (`3 * PATCH * PATCH`).
const PATCH_VALUES: usize = 3 * PATCH * PATCH;
/// Merged patches of one projected row (`MERGE * MERGE`).
const MERGE_VALUES: usize = MERGE * MERGE;
/// Base of the axial rotary embedding.
const ROPE_BASE: f32 = 10_000.0;
/// Largest accepted count of projected rows (`n_patches + 1 <= 4 * this + 1`).
pub(super) const MAX_IMAGE_POSITIONS: usize = 4096;
/// Tower blocks of the pinned checkpoint.
const LAYERS: usize = 23;

/// Keys per attention streaming block. One head's transient scratch is
/// `n_pos * ATTN_K_BLOCK` scores plus `HEAD_DIM * n_pos` of accumulator —
/// never an `n_pos * n_pos` matrix, and never shared across heads.
const ATTN_K_BLOCK: usize = 128;

use super::{Result, VisionErrorKind};

/// Project one preprocessed image to its residual rows.
///
/// `pixels` is the caller's preprocessor output for the whole padded image:
/// `height` rows of `width` interleaved RGB floats, already padded to the
/// patch grid and normalized per the pinned `inkling2v` spec. Nothing is
/// resized or renormalized here. The result holds one row of
/// [`LATENT_WIDTH`] floats per merged 2x2 patch block, in row-major block
/// order.
pub(super) fn encode(
    weights: &Weights,
    pixels: &[f32],
    width: usize,
    height: usize,
) -> Result<Vec<f32>> {
    let (grid_w, grid_h) = validate(weights, pixels, width, height)?;
    let n_patches = grid_w * grid_h;
    let n_pos = n_patches + 1;
    let n_merged = grid_w.div_ceil(MERGE) * grid_h.div_ceil(MERGE);

    let mut rope = Vec::with_capacity(n_pos * HEAD_DIM);
    build_rope_table(&mut rope, n_pos, grid_w);

    let mut hidden = vec![0.0f32; n_pos * WIDTH];
    let mut normed = vec![0.0f32; n_pos * WIDTH];
    let mut qkv = vec![0.0f32; n_pos * 3 * WIDTH];
    let mut ffn = vec![0.0f32; n_pos * FFN];
    let mut merged = vec![0.0f32; n_merged * MERGE_VALUES * WIDTH];
    let mut attn_t = vec![0.0f32; WIDTH * n_pos];
    let mut heads: Vec<HeadScratch> = (0..HEADS)
        .map(|_| HeadScratch {
            scores: vec![0.0; n_pos * ATTN_K_BLOCK],
            acc: vec![0.0; HEAD_DIM * n_pos],
            max: vec![0.0; n_pos],
            sum: vec![0.0; n_pos],
            rescale: vec![0.0; n_pos],
        })
        .collect();

    embed(&mut hidden, weights, pixels, width, grid_w, grid_h);
    layer_norm(&mut normed, &hidden, &weights.pre, weights.eps);
    std::mem::swap(&mut hidden, &mut normed);

    for block in &weights.blocks {
        // Attention: ln1 -> fused QKV -> bias + axial RoPE (+F16 K/V) ->
        // softmax attention -> attn_out + bias -> * ls1 -> residual.
        layer_norm(&mut normed, &hidden, &block.ln1, weights.eps);
        linear(&mut qkv, &block.qkv, &normed, n_pos, 3 * WIDTH, WIDTH);
        rope_split(&mut qkv, &block.qkv, &rope);
        attention(&mut attn_t, &qkv, &mut heads, n_pos);
        linear_t(&mut normed, &block.attn_out, &attn_t, n_pos, WIDTH, WIDTH);
        bias_scale_add(
            &mut hidden,
            &normed,
            block.attn_out.bias.as_deref(),
            &block.ls1,
        );

        // MLP: ln2 -> up + bias -> GELU -> down + bias -> * ls2 -> residual.
        layer_norm(&mut normed, &hidden, &block.ln2, weights.eps);
        linear(&mut ffn, &block.up, &normed, n_pos, FFN, WIDTH);
        gelu_in_place(&mut ffn, block.up.bias.as_deref(), FFN);
        linear(&mut normed, &block.down, &ffn, n_pos, WIDTH, FFN);
        bias_scale_add(&mut hidden, &normed, block.down.bias.as_deref(), &block.ls2);
    }

    // Drop the class row, merge 2x2 patch blocks, project. The projector's
    // middle activation reuses the (now dead) FFN buffer.
    merge_patches(&mut merged, &hidden, grid_w, grid_h);
    let proj_mid = &mut ffn[..n_merged * MERGE_VALUES * WIDTH];
    linear(
        proj_mid,
        &weights.mm1,
        &merged,
        n_merged,
        FFN,
        MERGE_VALUES * WIDTH,
    );
    gelu_in_place(proj_mid, None, FFN);
    let mut out = vec![0.0f32; n_merged * LATENT_WIDTH];
    linear(
        &mut out,
        &weights.mm2,
        proj_mid,
        n_merged,
        LATENT_WIDTH,
        FFN,
    );
    Ok(out)
}

/// Check the image shape and every weight length against the pinned geometry.
fn validate(
    weights: &Weights,
    pixels: &[f32],
    width: usize,
    height: usize,
) -> Result<(usize, usize)> {
    if width == 0 || height == 0 || width % PATCH != 0 || height % PATCH != 0 {
        return Err(VisionErrorKind::InvalidEncoderDimensions {
            width,
            height,
            patch: PATCH,
        }
        .into());
    }
    let (grid_w, grid_h) = (width / PATCH, height / PATCH);
    let n_merged = grid_w.div_ceil(MERGE) * grid_h.div_ceil(MERGE);
    if n_merged > MAX_IMAGE_POSITIONS {
        return Err(VisionErrorKind::PositionBudgetExceeded {
            rows: n_merged,
            limit: MAX_IMAGE_POSITIONS,
        }
        .into());
    }
    let expected_pixels = width * height * 3;
    if pixels.len() != expected_pixels {
        return Err(VisionErrorKind::PixelBufferLengthMismatch {
            got: pixels.len(),
            expected: expected_pixels,
            width,
            height,
        }
        .into());
    }
    let norm = |n: &Norm, name: &str| -> Result<()> {
        if n.weight.len() != WIDTH {
            return Err(VisionErrorKind::InvalidWeightLength {
                tensor: format!("{name}.weight").into(),
                got: n.weight.len(),
                expected: WIDTH,
            }
            .into());
        }
        if n.bias.len() != WIDTH {
            return Err(VisionErrorKind::InvalidWeightLength {
                tensor: format!("{name}.bias").into(),
                got: n.bias.len(),
                expected: WIDTH,
            }
            .into());
        }
        Ok(())
    };
    let lin = |l: &Linear, rows: usize, cols: usize, name: &str| -> Result<()> {
        if l.weight.len() != rows * cols {
            return Err(VisionErrorKind::InvalidWeightLength {
                tensor: format!("{name}.weight").into(),
                got: l.weight.len(),
                expected: rows * cols,
            }
            .into());
        }
        if let Some(bias) = &l.bias {
            if bias.len() != rows {
                return Err(VisionErrorKind::InvalidWeightLength {
                    tensor: format!("{name}.bias").into(),
                    got: bias.len(),
                    expected: rows,
                }
                .into());
            }
        }
        Ok(())
    };
    if weights.patch.len() != WIDTH * PATCH_VALUES {
        return Err(VisionErrorKind::InvalidWeightLength {
            tensor: "v.patch_embd.weight".into(),
            got: weights.patch.len(),
            expected: WIDTH * PATCH_VALUES,
        }
        .into());
    }
    if weights.positions.len() != POS_GRID * POS_GRID * WIDTH {
        return Err(VisionErrorKind::InvalidWeightLength {
            tensor: "v.position_embd.weight".into(),
            got: weights.positions.len(),
            expected: POS_GRID * POS_GRID * WIDTH,
        }
        .into());
    }
    if weights.cls.len() != WIDTH {
        return Err(VisionErrorKind::InvalidWeightLength {
            tensor: "v.class_embd".into(),
            got: weights.cls.len(),
            expected: WIDTH,
        }
        .into());
    }
    norm(&weights.pre, "pre_ln")?;
    lin(&weights.mm1, FFN, MERGE_VALUES * WIDTH, "mm.1")?;
    lin(&weights.mm2, LATENT_WIDTH, FFN, "mm.2")?;
    if weights.blocks.len() != LAYERS {
        return Err(VisionErrorKind::InvalidBlockCount {
            got: weights.blocks.len(),
            expected: LAYERS,
        }
        .into());
    }
    for (l, block) in weights.blocks.iter().enumerate() {
        norm(&block.ln1, &format!("blk.{l}.ln1"))?;
        norm(&block.ln2, &format!("blk.{l}.ln2"))?;
        lin(&block.qkv, 3 * WIDTH, WIDTH, &format!("blk.{l}.qkv"))?;
        lin(&block.attn_out, WIDTH, WIDTH, &format!("blk.{l}.attn_out"))?;
        lin(&block.up, FFN, WIDTH, &format!("blk.{l}.ffn_up"))?;
        lin(&block.down, WIDTH, FFN, &format!("blk.{l}.ffn_down"))?;
        if block.ls1.len() != WIDTH {
            return Err(VisionErrorKind::InvalidWeightLength {
                tensor: format!("blk.{l}.ls1.weight").into(),
                got: block.ls1.len(),
                expected: WIDTH,
            }
            .into());
        }
        if block.ls2.len() != WIDTH {
            return Err(VisionErrorKind::InvalidWeightLength {
                tensor: format!("blk.{l}.ls2.weight").into(),
                got: block.ls2.len(),
                expected: WIDTH,
            }
            .into());
        }
    }
    Ok((grid_w, grid_h))
}

/// `dst = x * weight^T (+ bias)`: `tokens x rows` from `tokens x cols`, with
/// `weight` row-major `rows x cols`. Runs on the caller's rayon pool.
fn linear(dst: &mut [f32], weight: &Linear, x: &[f32], tokens: usize, rows: usize, cols: usize) {
    debug_assert_eq!(weight.weight.len(), rows * cols);
    debug_assert_eq!(dst.len(), tokens * rows);
    debug_assert_eq!(x.len(), tokens * cols);
    // SAFETY: the strides below describe exactly the row-major layouts of
    // `weight` (rows x cols), `x` (tokens x cols) and `dst` (tokens x rows),
    // all of which outlive the call.
    unsafe {
        gemm::<f32>(
            rows,
            tokens,
            cols,
            dst.as_mut_ptr(),
            rows as isize,
            1,
            false,
            weight.weight.as_ptr(),
            1,
            cols as isize,
            x.as_ptr(),
            cols as isize,
            1,
            0.0,
            1.0,
            false,
            false,
            false,
            Parallelism::Rayon(0),
        );
    }
}

/// [`linear`] for activations held channel-major (`[cols, tokens]`, the
/// transposed attention output).
fn linear_t(dst: &mut [f32], weight: &Linear, x: &[f32], tokens: usize, rows: usize, cols: usize) {
    debug_assert_eq!(weight.weight.len(), rows * cols);
    debug_assert_eq!(dst.len(), tokens * rows);
    debug_assert_eq!(x.len(), tokens * cols);
    // SAFETY: as `linear`, with `x` channel-major `[cols, tokens]`.
    unsafe {
        gemm::<f32>(
            rows,
            tokens,
            cols,
            dst.as_mut_ptr(),
            rows as isize,
            1,
            false,
            weight.weight.as_ptr(),
            1,
            cols as isize,
            x.as_ptr(),
            1,
            tokens as isize,
            0.0,
            1.0,
            false,
            false,
            false,
            Parallelism::Rayon(0),
        );
    }
}

/// Layer norm of every row of `x`, with mean and variance accumulated in `f64`
/// as ggml's CPU norm does, then `(x - mean) / sqrt(var + eps) * w + b` in
/// `f32`.
fn layer_norm(dst: &mut [f32], x: &[f32], norm: &Norm, eps: f32) {
    dst.par_chunks_exact_mut(WIDTH)
        .zip(x.par_chunks_exact(WIDTH))
        .for_each(|(out, row)| {
            let sum: f64 = row.iter().map(|v| f64::from(*v)).sum();
            let mean = (sum / WIDTH as f64) as f32;
            let mut sum2 = 0.0f64;
            for v in row {
                let d = *v - mean;
                sum2 += f64::from(d * d);
            }
            let variance = (sum2 / WIDTH as f64) as f32;
            let scale = 1.0f32 / (variance + eps).sqrt();
            for (((o, v), g), b) in out.iter_mut().zip(row).zip(&norm.weight).zip(&norm.bias) {
                *o = (*v - mean) * scale * g + b;
            }
        });
}

/// `residual += (x (+ bias)) * scale` elementwise, the layer-scale residual of
/// the tower. `x`, `residual` and `scale` are all `[.., WIDTH]`.
fn bias_scale_add(residual: &mut [f32], x: &[f32], bias: Option<&[f32]>, scale: &[f32]) {
    residual
        .par_chunks_exact_mut(WIDTH)
        .zip(x.par_chunks_exact(WIDTH))
        .for_each(|(res, row)| match bias {
            Some(bias) => {
                for ((r, v), (b, s)) in res.iter_mut().zip(row).zip(bias.iter().zip(scale)) {
                    *r += (*v + *b) * *s;
                }
            }
            None => {
                for ((r, v), s) in res.iter_mut().zip(row).zip(scale) {
                    *r += *v * *s;
                }
            }
        });
}

/// GELU of erf, in place, with the optional bias folded in first:
/// `x = 0.5 * x * (1 + erf(x / sqrt(2)))`, `erff` from the pure-Rust libm.
fn gelu_in_place(x: &mut [f32], bias: Option<&[f32]>, width: usize) {
    const SQRT1_2: f32 = 0.70710678118654752440;
    x.par_chunks_exact_mut(width).for_each(|row| match bias {
        Some(bias) => {
            for (v, b) in row.iter_mut().zip(bias) {
                let t = *v + *b;
                *v = 0.5 * t * (1.0 + libm::erff(t * SQRT1_2));
            }
        }
        None => {
            for v in row.iter_mut() {
                *v = 0.5 * *v * (1.0 + libm::erff(*v * SQRT1_2));
            }
        }
    });
}

/// Gather the patch matrix, run the patch embedding over it, add the
/// bilinearly resized position embedding and prepend the class row. On exit
/// `hidden` holds `[n_patches + 1, WIDTH]` with the class row first.
fn embed(
    hidden: &mut [f32],
    weights: &Weights,
    pixels: &[f32],
    width: usize,
    grid_w: usize,
    grid_h: usize,
) {
    let n_patches = grid_w * grid_h;
    // im2col in the ggml order `iic * (KH * KW) + ikh * KW + ikw`: one row of
    // PATCH_VALUES floats per patch, channel-major, then kernel row, column.
    let mut im2col = vec![0.0f32; n_patches * PATCH_VALUES];
    im2col
        .par_chunks_exact_mut(PATCH_VALUES)
        .enumerate()
        .for_each(|(p, row)| {
            let (py, px) = (p / grid_w, p % grid_w);
            for (k, v) in row.iter_mut().enumerate() {
                let c = k / (PATCH * PATCH);
                let rem = k % (PATCH * PATCH);
                let ky = rem / PATCH;
                let kx = rem % PATCH;
                let i = ((py * PATCH + ky) * width + px * PATCH + kx) * 3 + c;
                *v = pixels[i];
            }
        });

    // Patch embedding over the gathered patches; this checkpoint has no bias.
    // SAFETY: as `linear`, with the im2col rows as activations.
    unsafe {
        gemm::<f32>(
            WIDTH,
            n_patches,
            PATCH_VALUES,
            hidden[WIDTH..].as_mut_ptr(),
            WIDTH as isize,
            1,
            false,
            weights.patch.as_ptr(),
            1,
            PATCH_VALUES as isize,
            im2col.as_ptr(),
            PATCH_VALUES as isize,
            1,
            0.0,
            1.0,
            false,
            false,
            false,
            Parallelism::Rayon(0),
        );
    }

    // Bilinear position taps per patch: align-corners-false with the 0.5
    // pixel offset of ggml's f32 upscale, four taps weighted and summed.
    hidden[WIDTH..]
        .par_chunks_exact_mut(WIDTH)
        .enumerate()
        .for_each(|(p, row)| {
            let (py, px) = (p / grid_w, p % grid_w);
            let (y0, y1, dy) = axis_taps(py, grid_h);
            let (x0, x1, dx) = axis_taps(px, grid_w);
            let wa = (1.0 - dx) * (1.0 - dy);
            let wb = dx * (1.0 - dy);
            let wc = (1.0 - dx) * dy;
            let wd = dx * dy;
            let at = |y: usize, x: usize| (y * POS_GRID + x) * WIDTH;
            let pa = &weights.positions[at(y0, x0)..at(y0, x0) + WIDTH];
            let pb = &weights.positions[at(y0, x1)..at(y0, x1) + WIDTH];
            let pc = &weights.positions[at(y1, x0)..at(y1, x0) + WIDTH];
            let pd = &weights.positions[at(y1, x1)..at(y1, x1) + WIDTH];
            for ((((o, a), b), c), d) in row.iter_mut().zip(pa).zip(pb).zip(pc).zip(pd) {
                *o += *a * wa + *b * wb + *c * wc + *d * wd;
            }
        });
    hidden[..WIDTH].copy_from_slice(&weights.cls);
}

/// The two taps and interpolation distance of `index` on an axis of `size`
/// patches, read from the learned table of [`POS_GRID`] positions: source
/// coordinate `(index + 0.5) * POS_GRID / size - 0.5`, both taps clamped to
/// the table, the distance clamped to `[0, 1]`.
fn axis_taps(index: usize, size: usize) -> (usize, usize, f32) {
    let src = (index as f32 + 0.5) * POS_GRID as f32 / size as f32 - 0.5;
    let floor = src.floor();
    let lo = (floor as i64).clamp(0, POS_GRID as i64 - 1) as usize;
    let hi = (floor as i64 + 1).clamp(0, POS_GRID as i64 - 1) as usize;
    // The distance is measured from the clamped low tap, as ggml's upscale
    // does: a source coordinate below the table pins the weight to the
    // corner instead of splitting it.
    let distance = (src - lo as f32).clamp(0.0, 1.0);
    (lo, hi, distance)
}

/// Add the QKV biases in place, rotate the Q and K pairs of every head by the
/// axial RoPE table, and round attention K and V through F16 (round to nearest
/// even), leaving Q in F32 — the split the CPU flash attention of the pinned
/// mtmd build computes with. `qkv` stays `[n_pos, 3 * WIDTH]` with Q, K, V as
/// its column thirds.
fn rope_split(qkv: &mut [f32], qkv_weight: &Linear, rope: &[f32]) {
    let Some(bias) = qkv_weight.bias.as_deref() else {
        return;
    };
    let pairs = HEAD_DIM / 2;
    qkv.par_chunks_exact_mut(3 * WIDTH)
        .enumerate()
        .for_each(|(t, row)| {
            let angles = &rope[t * HEAD_DIM..(t + 1) * HEAD_DIM];
            for head in 0..HEADS {
                for j in 0..pairs {
                    let (c, s) = rope_angles(angles, j);
                    let d0 = head * HEAD_DIM + 2 * j;
                    // Q: bias, rotation, stays F32.
                    let q0 = row[d0] + bias[d0];
                    let q1 = row[d0 + 1] + bias[d0 + 1];
                    row[d0] = q0 * c - q1 * s;
                    row[d0 + 1] = q0 * s + q1 * c;
                    // K: bias, rotation, then the F16 round trip.
                    let k0 = row[WIDTH + d0] + bias[WIDTH + d0];
                    let k1 = row[WIDTH + d0 + 1] + bias[WIDTH + d0 + 1];
                    row[WIDTH + d0] = round_f16(k0 * c - k1 * s);
                    row[WIDTH + d0 + 1] = round_f16(k0 * s + k1 * c);
                }
            }
            // V carries no rotation, only the bias and the F16 round trip.
            for (v, b) in row[2 * WIDTH..].iter_mut().zip(&bias[2 * WIDTH..]) {
                *v = round_f16(*v + *b);
            }
        });
}

/// The `(cos, sin)` of channel pair `j` of a head from one token's angle
/// table: pairs `[0, 16)` turn by the column position, pairs `[16, 32)` by
/// the line position. `angles` holds the token's `HEAD_DIM` table values,
/// the column pairs first.
fn rope_angles(angles: &[f32], j: usize) -> (f32, f32) {
    let half = HEAD_DIM / 4;
    let base = if j < half { 0 } else { 2 * half };
    let k = 2 * (j % half);
    (angles[base + k], angles[base + k + 1])
}

/// Fill the per-token RoPE table: `HEAD_DIM` values per token, the 16 `(cos,
/// sin)` pairs of its column position followed by the 16 of its line position.
/// Pair `j` of an axis turns by `position * ROPE_BASE^(-j/16)`, the frequency
/// built by repeated multiplication as ggml's rope cache does. Token 0 is the
/// class row at `(0, 0)`; patch `p` sits at `(p % grid_w + 1, p / grid_w + 1)`.
fn build_rope_table(table: &mut Vec<f32>, n_pos: usize, grid_w: usize) {
    let half = HEAD_DIM / 4;
    let theta_scale = ROPE_BASE.powf(-1.0 / half as f32);
    table.clear();
    table.resize(n_pos * HEAD_DIM, 0.0);
    for t in 0..n_pos {
        let (line, column) = if t == 0 {
            (0.0f32, 0.0f32)
        } else {
            let p = t - 1;
            ((p / grid_w + 1) as f32, (p % grid_w + 1) as f32)
        };
        for (position, offset) in [(column, 0usize), (line, 2 * half)] {
            let mut theta = position;
            for j in 0..half {
                table[t * HEAD_DIM + offset + 2 * j] = theta.cos();
                table[t * HEAD_DIM + offset + 2 * j + 1] = theta.sin();
                theta *= theta_scale;
            }
        }
    }
}

/// Per-head attention scratch, owned so the head loop can run in parallel
/// without touching a shared workspace.
struct HeadScratch {
    scores: Vec<f32>,
    acc: Vec<f32>,
    max: Vec<f32>,
    sum: Vec<f32>,
    rescale: Vec<f32>,
}

/// One attention pass over the split QKV buffer, writing the transposed
/// `[WIDTH, n_pos]` attention output that the `attn_out` projection reads.
/// Heads run in parallel over their own scratch; each head streams the keys
/// in [`ATTN_K_BLOCK`] blocks through the online softmax recurrence.
fn attention(attn_t: &mut [f32], qkv: &[f32], heads: &mut [HeadScratch], n_pos: usize) {
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    attn_t
        .par_chunks_exact_mut(HEAD_DIM * n_pos)
        .zip(heads.par_iter_mut())
        .enumerate()
        .for_each(|(h, (out, scratch))| {
            attention_head(out, qkv, h, n_pos, scale, scratch);
        });
}

fn attention_head(
    out: &mut [f32],
    qkv: &[f32],
    h: usize,
    n_pos: usize,
    scale: f32,
    scratch: &mut HeadScratch,
) {
    let HeadScratch {
        scores,
        acc,
        max,
        sum,
        rescale,
    } = scratch;
    let scores = &mut scores[..n_pos * ATTN_K_BLOCK];
    let acc = &mut acc[..HEAD_DIM * n_pos];
    acc.fill(0.0);
    max.fill(f32::NEG_INFINITY);
    sum.fill(0.0);

    let q_head = &qkv[h * HEAD_DIM..];
    let k_head = &qkv[WIDTH + h * HEAD_DIM..];
    let v_head = &qkv[2 * WIDTH + h * HEAD_DIM..];

    for k0 in (0..n_pos).step_by(ATTN_K_BLOCK) {
        let kb = ATTN_K_BLOCK.min(n_pos - k0);
        let block = &mut scores[..n_pos * kb];
        // scores[t][k] = (q[t] . k[k0 + k]) * scale.
        // SAFETY: the strides describe the head slices of the row-major QKV
        // buffer and the `[n_pos, kb]` score block.
        unsafe {
            gemm::<f32>(
                kb,
                n_pos,
                HEAD_DIM,
                block.as_mut_ptr(),
                kb as isize,
                1,
                false,
                k_head.as_ptr().add(k0 * 3 * WIDTH),
                1,
                (3 * WIDTH) as isize,
                q_head.as_ptr(),
                (3 * WIDTH) as isize,
                1,
                0.0,
                scale,
                false,
                false,
                false,
                Parallelism::None,
            );
        }
        // Row maxima, then the rescale factors of the running softmax.
        for t in 0..n_pos {
            let row = &block[t * kb..(t + 1) * kb];
            let mut m = f32::NEG_INFINITY;
            for v in row {
                m = m.max(*v);
            }
            let new_max = max[t].max(m);
            rescale[t] = if max[t] == f32::NEG_INFINITY {
                1.0
            } else {
                exp_f32(max[t] - new_max)
            };
            max[t] = new_max;
        }
        // Exponentiate into probabilities and fold them into the running sums.
        for t in 0..n_pos {
            let row = &mut block[t * kb..(t + 1) * kb];
            let m = max[t];
            let mut s = 0.0;
            for v in row.iter_mut() {
                *v = exp_f32(*v - m);
                s += *v;
            }
            sum[t] = sum[t] * rescale[t] + s;
        }
        // acc[.][t] *= rescale[t], then acc += P^T V over the block.
        for d in 0..HEAD_DIM {
            let row = &mut acc[d * n_pos..(d + 1) * n_pos];
            for (r, f) in row.iter_mut().zip(&rescale[..n_pos]) {
                *r *= f;
            }
        }
        // SAFETY: the strides describe P as `[n_pos, kb]` row-major, V as the
        // head slice of the QKV buffer, and acc as `[HEAD_DIM, n_pos]`.
        unsafe {
            gemm::<f32>(
                HEAD_DIM,
                n_pos,
                kb,
                acc.as_mut_ptr(),
                1,
                n_pos as isize,
                true,
                v_head.as_ptr().add(k0 * 3 * WIDTH),
                (3 * WIDTH) as isize,
                1,
                block.as_ptr(),
                kb as isize,
                1,
                1.0,
                1.0,
                false,
                false,
                false,
                Parallelism::None,
            );
        }
    }
    // Normalize and write the transposed head output.
    for d in 0..HEAD_DIM {
        let row = &mut acc[d * n_pos..(d + 1) * n_pos];
        for (o, s) in row.iter_mut().zip(&sum[..n_pos]) {
            *o /= *s;
        }
    }
    out.copy_from_slice(acc);
}

/// Gather the 2x2 merge blocks of the tower output into
/// `[n_merged, MERGE_VALUES * WIDTH]`, dropping the class row. A patch grid
/// with an odd side zero-pads exactly as the graph's merge permute does.
fn merge_patches(dst: &mut [f32], hidden: &[f32], grid_w: usize, grid_h: usize) {
    let merged_w = grid_w.div_ceil(MERGE);
    dst.par_chunks_exact_mut(MERGE_VALUES * WIDTH)
        .enumerate()
        .for_each(|(m, row)| {
            let (wy, wx) = (m / merged_w, m % merged_w);
            for dy in 0..MERGE {
                for dx in 0..MERGE {
                    let (sy, sx) = (wy * MERGE + dy, wx * MERGE + dx);
                    let out = &mut row[(dy * MERGE + dx) * WIDTH..][..WIDTH];
                    if sy < grid_h && sx < grid_w {
                        let p = sy * grid_w + sx;
                        out.copy_from_slice(&hidden[(1 + p) * WIDTH..(2 + p) * WIDTH]);
                    } else {
                        out.fill(0.0);
                    }
                }
            }
        });
}

/// Round `x` to the nearest F16 value (ties to even) and widen it back,
/// matching the F16C conversion the CPU oracle applies to attention K and V.
fn round_f16(x: f32) -> f32 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let rest = bits & 0x7FFF_FFFF;
    if rest >= 0x7F80_0000 {
        // Inf and NaN: F16C keeps them.
        return x;
    }
    let exp32 = ((rest >> 23) & 0xFF) as i32;
    let man32 = rest & 0x007F_FFFF;
    let e = exp32 - 127 + 15;
    if e >= 0x1F {
        // Overflow rounds to infinity of the same sign.
        return f32::from_bits(((sign as u32) << 16) | 0x7F80_0000);
    }
    let half = if e >= 1 {
        // Normal F16: drop 13 mantissa bits, round to nearest even. The
        // carry can reach the exponent, and 0x7BFF + 1 is infinity.
        let kept = ((e as u32) << 10) | (man32 >> 13);
        let rem = man32 & 0x1FFF;
        if rem > 0x1000 || (rem == 0x1000 && kept & 1 == 1) {
            kept + 1
        } else {
            kept
        }
    } else if e >= -10 {
        // Subnormal F16: the implicit bit joins the mantissa first.
        let m = man32 | 0x0080_0000;
        let shift = (14 - e) as u32;
        let kept = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let halfway = 1 << (shift - 1);
        if rem > halfway || (rem == halfway && kept & 1 == 1) {
            kept + 1
        } else {
            kept
        }
    } else {
        0
    };
    if half == 0 {
        return f32::from_bits((sign as u32) << 16);
    }
    // Widen the F16 bits back to F32.
    let exp16 = ((half >> 10) & 0x1F) as i32;
    let man16 = (half & 0x03FF) as u32;
    if exp16 == 0x1F {
        return f32::from_bits(((sign as u32) << 16) | 0x7F80_0000);
    }
    if exp16 == 0 {
        // Subnormal F16: man16 * 2^-24, exact in F32.
        f32::from_bits((sign as u32) << 16) + (man16 as f32) * 5.9604644775390625e-8
    } else {
        f32::from_bits(((sign as u32) << 16) | (((exp16 - 15 + 127) as u32) << 23) | (man16 << 13))
    }
}

/// `e^x` for the softmax: a degree-6 Taylor polynomial of `2^x` over the
/// fractional exponent, with the integer exponent carried in the mantissa.
/// Both the split and the polynomial run in `f64` — rounding either to `f32`
/// first costs between 2e-6 and 5e-6 of relative error — and the result lands
/// within about three ulps of `f32`, close to what the CPU oracle's `expf`
/// gives. Underflow past the smallest normal flushes to zero, which no
/// softmax sum can notice.
fn exp_f32(x: f32) -> f32 {
    const LOG2E: f64 = 1.4426950408889634;
    const C1: f64 = 0.6931471805599453;
    const C2: f64 = 0.2402265069591007;
    const C3: f64 = 0.055504108664821576;
    const C4: f64 = 0.009618129107628477;
    const C5: f64 = 0.0013333558146428441;
    const C6: f64 = 0.00015403530393381606;
    if x < -87.0 {
        return 0.0;
    }
    let y = f64::from(x) * LOG2E;
    // Round to the nearest integer by forcing the low mantissa bits out.
    let rounded = y + 6755399441055744.0;
    let n = rounded - 6755399441055744.0;
    let f = y - n;
    let scale = f32::from_bits(((n as i32 + 127) as u32) << 23);
    let poly = 1.0 + f * (C1 + f * (C2 + f * (C3 + f * (C4 + f * (C5 + f * C6)))));
    scale * poly as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_images_and_weights() {
        let weights = Weights {
            patch: Vec::new(),
            positions: Vec::new(),
            cls: Vec::new(),
            pre: Norm {
                weight: Vec::new(),
                bias: Vec::new(),
            },
            blocks: Vec::new(),
            mm1: Linear {
                weight: Vec::new(),
                bias: None,
            },
            mm2: Linear {
                weight: Vec::new(),
                bias: None,
            },
            eps: 1e-5,
            mean: [0.5; 3],
            std: [0.5; 3],
        };
        let pixels = vec![0.0f32; 40 * 40 * 3];
        // The image shape is checked before any weight length.
        assert!(encode(&weights, &pixels, 40, 40).is_err());
        assert!(encode(&weights, &pixels, 41, 40).is_err());
        assert!(encode(&weights, &pixels, 40, 41).is_err());
        assert!(encode(&weights, &pixels[..pixels.len() - 3], 40, 40).is_err());
        let wide = 40 * 2 * MAX_IMAGE_POSITIONS as usize;
        let huge = vec![0.0f32; wide * 80 * 3];
        assert!(encode(&weights, &huge, wide, 80).is_err());
    }

    #[test]
    fn axis_taps_match_the_reference_formula() {
        // The transformers formulation of the same taps, recomputed here from
        // first principles: both taps clamp, and the first tap's distance is
        // measured after clamping, as ggml's upscale does.
        for size in [1usize, 12, 32, 33, 54, 64] {
            for index in 0..size {
                let src = (index as f32 + 0.5) * POS_GRID as f32 / size as f32 - 0.5;
                let floor = src.floor();
                let expected: Vec<(usize, f32)> = [0i64, 1]
                    .iter()
                    .map(|&offset| {
                        let raw = floor as i64 + offset;
                        let tap = raw.clamp(0, POS_GRID as i64 - 1) as usize;
                        let distance = (src - floor - offset as f32).abs();
                        (tap, (1.0 - distance).max(0.0))
                    })
                    .collect();
                let (lo, hi, d) = axis_taps(index, size);
                assert_eq!(lo, expected[0].0, "tap at {index}/{size}");
                assert_eq!(hi, expected[1].0, "tap at {index}/{size}");
                assert_eq!(
                    d,
                    (src - lo as f32).clamp(0.0, 1.0),
                    "distance at {index}/{size}"
                );
                // The two formulations weight the same values: the clamped
                // first tap is measured from `lo`, the second from `hi`.
                assert!(
                    (1.0 - d - expected[0].1).abs() < 1e-6 || expected[0].0 == expected[1].0,
                    "first weight at {index}/{size}"
                );
            }
        }
    }

    #[test]
    fn rope_table_is_column_pairs_then_line_pairs() {
        let n_pos = 3 * 4 + 1;
        let mut table = Vec::new();
        build_rope_table(&mut table, n_pos, 4);
        let theta_scale = ROPE_BASE.powf(-1.0 / 16.0);
        for t in 0..n_pos {
            let (line, column) = if t == 0 {
                (0.0f32, 0.0f32)
            } else {
                let p = t - 1;
                ((p / 4 + 1) as f32, (p % 4 + 1) as f32)
            };
            // `powi` and the table's repeated multiplication round
            // differently, so compare with a few ulps of slack.
            let mut theta = column;
            for j in 0..16 {
                let angle = column * theta_scale.powi(j as i32);
                assert!((table[t * HEAD_DIM + 2 * j] - angle.cos()).abs() < 1e-6);
                assert!((table[t * HEAD_DIM + 2 * j + 1] - angle.sin()).abs() < 1e-6);
                let angle = line * theta_scale.powi(j as i32);
                assert!((table[t * HEAD_DIM + 32 + 2 * j] - angle.cos()).abs() < 1e-6);
                assert!((table[t * HEAD_DIM + 32 + 2 * j + 1] - angle.sin()).abs() < 1e-6);
                // The table is built by repeated multiplication, as ggml's
                // rope cache is.
                assert_eq!(table[t * HEAD_DIM + 2 * j], theta.cos());
                theta *= theta_scale;
            }
        }
    }

    #[test]
    fn round_f16_matches_the_grid() {
        assert_eq!(round_f16(1.0), 1.0);
        assert_eq!(round_f16(0.0), 0.0);
        assert_eq!(round_f16(-0.0), -0.0);
        assert_eq!(round_f16(2048.0 + 1.0), 2048.0);
        // 2051 is the exact midpoint of 2050 and 2052; the even one wins.
        assert_eq!(round_f16(2048.0 + 3.0), 2052.0);
        assert_eq!(round_f16(-2049.0), -2048.0);
        assert_eq!(round_f16(65505.0), 65504.0);
        assert_eq!(round_f16(65520.0), f32::INFINITY);
        assert_eq!(round_f16(-65520.0), f32::NEG_INFINITY);
        assert_eq!(round_f16(5.9604644775390625e-8), 5.9604644775390625e-8);
        assert_eq!(round_f16(2.98023223876953125e-8), 0.0);
        assert!(round_f16(f32::NAN).is_nan());
        assert_eq!(round_f16(f32::INFINITY), f32::INFINITY);
        // The midpoint of 1.0 and the next representable value ties to even.
        assert_eq!(round_f16(1.00048828125), 1.0);
        assert_eq!(round_f16(1.00244140625), 1.001953125);
    }

    #[test]
    fn exp_f32_stays_close_to_the_intrinsic() {
        for i in -870..=100 {
            let x = i as f32 / 10.0;
            let expected = x.exp();
            let got = exp_f32(x);
            let err = ((got - expected) / expected).abs();
            assert!(err < 3e-7, "exp({x}) = {got}, expected {expected}");
        }
        assert_eq!(exp_f32(-100.0), 0.0);
    }

    #[test]
    fn linear_matches_a_naive_reference() {
        let (tokens, rows, cols) = (4usize, 3, 5);
        let weight = Linear {
            weight: (0..rows * cols).map(|i| (i as f32 % 7.0) - 3.0).collect(),
            bias: Some((0..rows).map(|i| i as f32 * 0.25).collect()),
        };
        let x: Vec<f32> = (0..tokens * cols)
            .map(|i| ((i * 13) % 11) as f32 / 11.0 - 0.5)
            .collect();
        let mut dst = vec![0.0f32; tokens * rows];
        linear(&mut dst, &weight, &x, tokens, rows, cols);
        for t in 0..tokens {
            for r in 0..rows {
                let mut sum = 0.0f32;
                for c in 0..cols {
                    sum += x[t * cols + c] * weight.weight[r * cols + c];
                }
                assert!(
                    (dst[t * rows + r] - sum).abs() < 1e-5,
                    "linear [{t}][{r}] = {} vs {sum}",
                    dst[t * rows + r]
                );
            }
        }
        // The channel-major variant must agree on the same activations.
        let mut xt = vec![0.0f32; cols * tokens];
        for t in 0..tokens {
            for c in 0..cols {
                xt[c * tokens + t] = x[t * cols + c];
            }
        }
        let mut dst_t = vec![0.0f32; tokens * rows];
        linear_t(&mut dst_t, &weight, &xt, tokens, rows, cols);
        for (a, b) in dst.iter().zip(&dst_t) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn attention_matches_a_naive_reference() {
        let n_pos = 5;
        let mut qkv = vec![0.0f32; n_pos * 3 * WIDTH];
        for t in 0..n_pos {
            for c in 0..3 * WIDTH {
                qkv[t * 3 * WIDTH + c] = ((t * 31 + c * 7) % 97) as f32 / 97.0 - 0.5;
            }
        }
        let mut heads: Vec<HeadScratch> = (0..HEADS)
            .map(|_| HeadScratch {
                scores: vec![0.0; n_pos * ATTN_K_BLOCK],
                acc: vec![0.0; HEAD_DIM * n_pos],
                max: vec![0.0; n_pos],
                sum: vec![0.0; n_pos],
                rescale: vec![0.0; n_pos],
            })
            .collect();
        let mut attn_t = vec![0.0f32; WIDTH * n_pos];
        attention(&mut attn_t, &qkv, &mut heads, n_pos);

        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        for h in 0..HEADS {
            for t in 0..n_pos {
                let q = &qkv[t * 3 * WIDTH + h * HEAD_DIM..][..HEAD_DIM];
                let mut scores = vec![0.0f32; n_pos];
                for (j, s) in scores.iter_mut().enumerate() {
                    let k = &qkv[j * 3 * WIDTH + WIDTH + h * HEAD_DIM..][..HEAD_DIM];
                    *s = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
                }
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut total = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max).exp();
                    total += *s;
                }
                for d in 0..HEAD_DIM {
                    let mut out = 0.0f32;
                    for (j, s) in scores.iter().enumerate() {
                        let v = qkv[j * 3 * WIDTH + 2 * WIDTH + h * HEAD_DIM + d];
                        out += s * v;
                    }
                    out /= total;
                    let got = attn_t[(h * HEAD_DIM + d) * n_pos + t];
                    assert!(
                        (got - out).abs() < 1e-4,
                        "head {h} token {t} dim {d}: {got} vs {out}"
                    );
                }
            }
        }
    }

    #[test]
    fn merge_drops_cls_and_pads_odd_grids() {
        let (grid_w, grid_h) = (3, 3);
        let n_pos = grid_w * grid_h + 1;
        let mut hidden = vec![0.0f32; n_pos * WIDTH];
        for p in 0..grid_w * grid_h {
            for (c, v) in hidden[(1 + p) * WIDTH..(2 + p) * WIDTH]
                .iter_mut()
                .enumerate()
            {
                *v = p as f32 + 0.001 * c as f32;
            }
        }
        let mut merged = vec![0.0f32; 4 * MERGE_VALUES * WIDTH];
        merge_patches(&mut merged, &hidden, grid_w, grid_h);
        for m in 0..4 {
            let (wy, wx) = (m / 2, m % 2);
            for dy in 0..MERGE {
                for dx in 0..MERGE {
                    let out =
                        &merged[m * MERGE_VALUES * WIDTH + (dy * MERGE + dx) * WIDTH..][..WIDTH];
                    let (sy, sx) = (wy * MERGE + dy, wx * MERGE + dx);
                    if sy < grid_h && sx < grid_w {
                        let p = sy * grid_w + sx;
                        for (c, v) in out.iter().enumerate() {
                            assert_eq!(*v, p as f32 + 0.001 * c as f32);
                        }
                    } else {
                        assert!(out.iter().all(|v| *v == 0.0));
                    }
                }
            }
        }
    }
}
