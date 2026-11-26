// Inkling 2 Mini (inkling2_loop) decode matvec and MoE experts for ROCm/HIP.
//
// Port of k_mv, k_moe_gu and k_moe_down from kernels.metal. k_mv multiplies one pre-normalized
// activation by a chain of matrix segments (Q4_K, Q6_K or BF16 rows; wtype 30 reads BF16 rows from
// PB, the router) and writes each output row straight out or through the short-conv + residual
// epilogue. k_moe_gu computes the gate and up rows of the TOPK routed experts (SiTU activation);
// k_moe_down down-projects them, sums the weighted expert outputs and applies the same post-conv +
// residual epilogue.
//
// The Metal k_mv's fused router top-k (post == 1: the last workgroup of the dispatch, found with the
// last_tg atomic counter, runs topk_sg) is not ported. The baseline sets post = 0 and dispatches
// k_topk separately, so no workgroup ever waits on another workgroup. MvArgs keeps the fused-path
// fields (post, ctr, bias_off, sel_off, wscale) because engine.rs packs that layout.
//
// ABI (decode_common.h): buffers W, PB, A, KV, CS, toks and an ArgPack. KV and toks are unused here.
// ArgPack index 0 carries this dispatch's argument struct, as engine.rs hands one struct per
// dispatch to buffer 5.
//
// k_mv:       grid (sum of ceil(seg.nrows / 8)), 128 threads (4 waves of 32). Wave sg of a
//             workgroup computes MV_NR = 2 rows of its segment; the 32 lanes split each 256-value
//             quantized block, BF16 rows 8 floats per lane per step.
// k_moe_gu:   grid (FF / 4, TOPK), 128 threads. Each wave computes gate row i and up row i of the
//             expert routed in slot k.
// k_moe_down: grid (E / 4), 64 threads (2 waves). Each wave accumulates 2 output rows over all TOPK
//             experts; lane + 32*s enumerates the (expert, 32-value block) items, TOPK*36 = 288.
//
// HIP notes:
//  * HIP vector types have no operators or scalar constructors: the float4 math of the reference is
//    spelled with make_float4 and components, same accumulation order.
//  * Q4_K scale ushorts stay 2-byte aligned (GGUF tensor bases are 32-byte aligned, block strides
//    even), so the ushort casts of the reference remain. Q8_0 / Q5_0 payload quads sit at 2-mod-4
//    offsets inside their 34/22-byte blocks and are read as bytes.
#include "decode_common.h"
#ifdef INK_ROCM_IQ3
#include "ggml-cuda/dequantize.cuh"
#endif

// mirrors engine.rs Seg: 20 32-bit fields (in2_off/norm_off/ss_* are packed for other dispatches)
struct alignas(4) Seg {
    uint w_lo, w_hi, row_bytes, wtype;
    uint nrows, K, tg_start, in_off;
    int in2_off, norm_off, ss_off, ss_n;
    uint out_off, epi; int res_off; uint cs_off;
    uint convw_off, from_pb, pad1, pad2;
};
static_assert(sizeof(Seg) == 80);

// mirrors engine.rs MvArgs; eps and the post/ctr/bias_off/sel_off/wscale half feed the dropped
// fused top-k, kept for the engine.rs layout
struct alignas(4) MvArgs {
    uint nseg; float eps; uint post, ctr, bias_off, sel_off; float wscale; uint pad;
    Seg seg[12];
};
static_assert(sizeof(MvArgs) == 992);

namespace {

using ink_quant::block_q4_K;
using ink_quant::block_q6_K;
using ink_quant::block_q8_0;
using ink_quant::block_q5_0;

// quantized row dot products against x in device memory. NR rows, row pointers w[r]. all 32 lanes
// participate; leaves per-lane partial sums in sumf[r] (caller simd_sums).
template <int NR>
__device__ void dot_q4k(const uchar *const *w, int nb, const float *x, uint lane, float *sumf) {
    const int ix = lane / 8, it = lane % 8, iq = it / 4, ir = it % 4;
    float yl[16], yh[16];
    for (int ib = ix; ib < nb; ib += 4) {
        const float *y4 = x + ib * 256 + 64 * iq + 8 * ir;
        float sumy[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i + 0];   sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i + 32];  sumy[1] += yl[i + 8];
            yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
            yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
        }
        for (int row = 0; row < NR; ++row) {
            const block_q4_K *b = (const block_q4_K *) w[row] + ib;
            const ushort *sc = (const ushort *) b->scales + iq;
            const ushort *q1 = (const ushort *) b->qs + 16 * iq + 4 * ir;
            const ushort *q2 = q1 + 32;
            ushort sc16[4];
            const uchar *sc8 = (const uchar *) sc16;
            sc16[0] = sc[0] & 0x3f3f;
            sc16[1] = sc[2] & 0x3f3f;
            sc16[2] = ((sc[4] >> 0) & 0x0f0f) | ((sc[0] & 0xc0c0) >> 2);
            sc16[3] = ((sc[4] >> 4) & 0x0f0f) | ((sc[2] & 0xc0c0) >> 2);
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f}, acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int i = 0; i < 4; ++i) {
                acc1[0] += yl[2 * i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2 * i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2 * i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2 * i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2 * i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2 * i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2 * i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2 * i + 9] * (q2[i] & 0xF000);
            }
            sumf[row] += __half2float(b->d) *
                         ((acc1[0] + 1.f / 256.f * acc1[1]) * sc8[0] +
                          (acc1[2] + 1.f / 256.f * acc1[3]) * sc8[1] * 1.f / 16.f +
                          (acc2[0] + 1.f / 256.f * acc2[1]) * sc8[4] +
                          (acc2[2] + 1.f / 256.f * acc2[3]) * sc8[5] * 1.f / 16.f) -
                         __half2float(b->dmin) * (sumy[0] * sc8[2] + sumy[1] * sc8[3] +
                                                  sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        }
    }
}

template <int NR>
__device__ void dot_q6k(const uchar *const *w, int nb, const float *x, uint lane, float *sumf) {
    const int tid = lane / 2, ix = lane % 2, ip = tid / 8, il = tid % 8, l0 = 4 * il, is = 8 * ip + l0 / 16;
    const int y_offset = 128 * ip + l0, q_offset_l = 64 * ip + l0, q_offset_h = 32 * ip + l0;
    float yl[16];
    for (int i = ix; i < nb; i += 2) {
        const float *y = x + i * 256 + y_offset;
        for (int l = 0; l < 4; ++l) {
            yl[4 * l + 0] = y[l + 0]; yl[4 * l + 1] = y[l + 32]; yl[4 * l + 2] = y[l + 64]; yl[4 * l + 3] = y[l + 96];
        }
        for (int row = 0; row < NR; ++row) {
            const block_q6_K *b = (const block_q6_K *) w[row] + i;
            const uchar *q1 = b->ql + q_offset_l;
            const uchar *q2 = q1 + 32;
            const uchar *qh = b->qh + q_offset_h;
            const int8_t *sc = b->scales + is;
            float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int l = 0; l < 4; ++l) {
                sums[0] += yl[4 * l + 0] * ((int8_t) ((q1[l] & 0xF) | ((qh[l] & 0x03) << 4)) - 32);
                sums[1] += yl[4 * l + 1] * ((int8_t) ((q2[l] & 0xF) | ((qh[l] & 0x0C) << 2)) - 32);
                sums[2] += yl[4 * l + 2] * ((int8_t) ((q1[l] >> 4)  | ((qh[l] & 0x30) << 0)) - 32);
                sums[3] += yl[4 * l + 3] * ((int8_t) ((q2[l] >> 4)  | ((qh[l] & 0xC0) >> 2)) - 32);
            }
            sumf[row] += __half2float(b->d) * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);
        }
    }
}

#ifdef INK_ROCM_IQ3
template <int NR>
__device__ void dot_q5k(const uchar *const *w, int nb, const float *x, uint lane,
                        float *tile, float *sumf) {
    // Each lane owns the eight tile entries written by two pinned 64-thread decoder lanes.
    // The tile is private to the wave; no lane reads or writes another lane's entries.
    const uint i = 64 * (lane / 8) + 4 * (lane % 8);
    for (int ib = 0; ib < nb; ++ib) {
        const float *v = x + ib * QK_K + i;
        for (int row = 0; row < NR; ++row) {
            dequantize_q5_K(w[row], ib, tile, 2 * lane);
            dequantize_q5_K(w[row], ib, tile, 2 * lane + 1);
            for (int j = 0; j < 4; ++j) {
                sumf[row] += v[j] * tile[i + j];
                sumf[row] += v[j + 32] * tile[i + j + 32];
            }
        }
    }
}

template <int NR>
__device__ void dot_q8_0(const uchar *const *w, int nb, const float *x, uint lane, float *sumf) {
    const int pair = lane % 16;
    for (int ib = lane / 16; ib < nb; ib += 2) {
        const float2 v = *(const float2 *) (x + ib * QK8_0 + 2 * pair);
        for (int row = 0; row < NR; ++row) {
            float2 q;
            dequantize_q8_0(w[row], ib, 2 * pair, q);
            sumf[row] += v.x * q.x + v.y * q.y;
        }
    }
}

#endif

template <int NR>
__device__ void dot_bf16(const uchar *const *w, int K, const float *x, uint lane, float *sumf) {
    for (int i = lane * 8; i < K; i += 256) {
        const float4 xa = *(const float4 *) (x + i), xb = *(const float4 *) (x + i + 4);
        for (int row = 0; row < NR; ++row) {
            const ushort4 a = *(const ushort4 *) (w[row] + 2 * i);
            const ushort4 b = *(const ushort4 *) (w[row] + 2 * i + 8);
            sumf[row] += dot(xa, make_float4(bf16f(a.x), bf16f(a.y), bf16f(a.z), bf16f(a.w))) +
                         dot(xb, make_float4(bf16f(b.x), bf16f(b.y), bf16f(b.z), bf16f(b.w)));
        }
    }
}

// one 32-value Q8_0 quad as float4 (signed bytes at 2-mod-4 offsets inside 34-byte blocks)
__device__ __forceinline__ float4 q8_quad(const int8_t *q) {
    return make_float4(q[0], q[1], q[2], q[3]);
}
// one Q5_0 quad: nibbles of q, each ORed with bit j of h as its high bit
__device__ __forceinline__ float4 q5_quad(uchar4 q, uint h) {
    return make_float4(float((q.x & 0xF) | ((h & 1) << 4)) - 16.0f,
                       float((q.y & 0xF) | (((h >> 1) & 1) << 4)) - 16.0f,
                       float((q.z & 0xF) | (((h >> 2) & 1) << 4)) - 16.0f,
                       float((q.w & 0xF) | (((h >> 3) & 1) << 4)) - 16.0f);
}

// down projection rows: Q8_0 or Q5_0 (K = FF); b indexes the 36 32-value blocks of a row
template <int NR>
__device__ void down_rows(const uchar *eb, uint row0, uint row_bytes, uint type, int b,
                          const float4 *xv, float wk, float *acc) {
    for (int rr = 0; rr < NR; rr++) {
        const uchar *rowp = eb + (ulong) (row0 + rr) * row_bytes;
        float sum = 0;
        if (type == 8) {
            const block_q8_0 *bq = (const block_q8_0 *) rowp + b;
            for (int i = 0; i < 8; i++) sum += dot(xv[i], q8_quad(bq->qs + 4 * i));
            sum *= __half2float(bq->d);
        } else {
            const block_q5_0 *bq = (const block_q5_0 *) rowp + b;
            const uint qh = as_type<uint>(make_uchar4(bq->qh[0], bq->qh[1], bq->qh[2], bq->qh[3]));
            for (int i = 0; i < 4; i++) {
                const uchar4 q = make_uchar4(bq->qs[4 * i + 0], bq->qs[4 * i + 1], bq->qs[4 * i + 2], bq->qs[4 * i + 3]);
                const uint hl = qh >> (4 * i), hh = qh >> (4 * i + 16);
                const float4 lo = q5_quad(q, hl);
                const float4 hi = q5_quad(make_uchar4((uchar) (q.x >> 4), (uchar) (q.y >> 4), (uchar) (q.z >> 4), (uchar) (q.w >> 4)), hh);
                sum += dot(xv[i], lo) + dot(xv[4 + i], hi);
            }
            sum *= __half2float(bq->d);
        }
        acc[rr] += wk * sum;
    }
}

__device__ void mv_epilogue(const Seg &S, uint row, float y, float *A, float *CS, const uchar *PB) {
    if (S.epi == 0) { A[S.out_off + row] = y; return; }
    // post short-conv (static taps) over channel `row`
    float *h = CS + S.cs_off + row * 3;
    const float *w = (const float *) (PB + S.convw_off) + row * 4;
    const float h0 = h[0], h1 = h[1], h2 = h[2];
    const float conv = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * y;
    h[0] = h1; h[1] = h2; h[2] = y;
    float o = (y + conv) * 0.4472135954999579f;  // 1/sqrt(5)
    if (S.res_off >= 0) o += A[S.res_off + row];
    A[S.out_off + row] = o;
}

} // namespace

#define MV_NSG 4
#define MV_NR  2
#define MV_ROWS (MV_NSG * MV_NR)

// inputs are pre-normalized; x is read straight from device memory (L1/L2 cached), no staging/barriers
INK_KERNEL(k_mv) {
    const MvArgs args = arg<MvArgs>(packed_args);
#ifdef INK_ROCM_IQ3
    extern __shared__ float quant_tiles[];
#endif
    const uint tg = blockIdx.x, sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint si = 0;
    while (si + 1 < args.nseg && tg >= args.seg[si + 1].tg_start) si++;
    const Seg &S = args.seg[si];
    const uint row0 = (tg - S.tg_start) * MV_ROWS + sg * MV_NR;
    if (row0 < S.nrows) {
        const ulong wbase = ulong(S.w_hi) << 32 | S.w_lo;
        const uchar *base = S.from_pb ? PB : W;
        const uchar *wp[MV_NR];
        for (int rr = 0; rr < MV_NR; rr++) wp[rr] = base + wbase + (ulong) min(row0 + rr, S.nrows - 1) * S.row_bytes;
        float sumf[MV_NR] = {0.0f, 0.0f};
        const float *x = A + S.in_off;
        if (S.wtype == 12) dot_q4k<MV_NR>(wp, S.K / 256, x, lane, sumf);
        else if (S.wtype == 14) dot_q6k<MV_NR>(wp, S.K / 256, x, lane, sumf);
#ifdef INK_ROCM_IQ3
        else if (S.wtype == 13) dot_q5k<MV_NR>(wp, S.K / QK_K, x, lane, quant_tiles + sg * QK_K, sumf);
        else if (S.wtype == 8) dot_q8_0<MV_NR>(wp, S.K / QK8_0, x, lane, sumf);
#endif
        else if (S.wtype == 30) dot_bf16<MV_NR>(wp, S.K, x, lane, sumf);
        else __builtin_trap();
        for (int rr = 0; rr < MV_NR; rr++) {
            const float y = simd_sum(sumf[rr]);
            if (lane == 0 && row0 + rr < S.nrows) mv_epilogue(S, row0 + rr, y, A, CS, PB);
        }
    }
}

namespace {

#define GU_NSG 4

// One wave computes gate row i and up row i of one expert -> SiTU.
__device__ __forceinline__ void moe_gu(const MoeArgs &a, const uchar *W, float *A) {
    const uint k = blockIdx.y;
    const uint sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = (int) A[a.sel_off + k];
    const uint i = blockIdx.x * GU_NSG + sg;
    const ulong base = (ulong(a.gu_hi) << 32 | a.gu_lo) + (ulong) e * a.gu_expert_bytes;
    const uchar *wp[2] = { W + base + (ulong) i * a.gu_row_bytes,
                           W + base + (ulong) (FF + i) * a.gu_row_bytes };
    float sumf[2] = {0.0f, 0.0f};
    dot_q4k<2>(wp, E / 256, A + a.x_off, lane, sumf);
    const float gt = simd_sum(sumf[0]), up = simd_sum(sumf[1]);
    if (lane == 0) {
        const float act = a.beta * tanhf(gt / a.beta) * sigm(gt) * (a.lbeta > 0 ? a.lbeta * tanhf(up / a.lbeta) : up);
        A[a.act_off + k * FF + i] = act;
    }
}

__device__ __forceinline__ void moe_post(const MoeArgs &a, const uchar *PB, float *A,
                                         float *CS, uint row, float y) {
    float *h = CS + a.cs_off + row * 3;
    const float *w = (const float *) (PB + a.convw_off) + row * 4;
    const float h0 = h[0], h1 = h[1], h2 = h[2];
    const float conv = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * y;
    h[0] = h1; h[1] = h2; h[2] = y;
    A[a.out_off + row] = A[a.res_off + row] + (y + conv) * 0.4472135954999579f;
}

// Down projection for all TOPK experts at once + weighted sum. Q8_0 or Q5_0 rows (K = FF);
// lane handles (expert, block) items f = lane + 32*s (TOPK*36 = 288 = 9*32).
#define DN_NSG 2
#define DN_NR  2

template <bool StoreSum>
__device__ __forceinline__ void moe_down(const MoeArgs &a, const uchar *W, const uchar *PB,
                                         float *A, float *CS, uint sum_off) {
    const uint tg = blockIdx.x, sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint row0 = (tg * DN_NSG + sg) * DN_NR;
    const ulong base = ulong(a.dn_hi) << 32 | a.dn_lo;
    float acc[DN_NR] = {0.0f, 0.0f};
    for (int s = 0; s < 9; s++) {
        const int f = lane + 32 * s, k = f / 36, b = f % 36;
        const float4 *x4 = (const float4 *) (A + a.act_off + k * FF + b * 32);
        float4 xv[8];
        for (int i = 0; i < 8; i++) xv[i] = x4[i];
        const int e = (int) A[a.sel_off + k];
        down_rows<DN_NR>(W + base + (ulong) e * a.dn_expert_bytes, row0, a.dn_row_bytes, a.dn_type, b, xv, A[a.sel_off + TOPK + k], acc);
    }
    for (int rr = 0; rr < DN_NR; rr++) {
        const float y = simd_sum(acc[rr]);
        if (lane == 0) {
            const uint row = row0 + rr;
            if constexpr (StoreSum) A[sum_off + row] = y;
            else moe_post(a, PB, A, CS, row, y);
        }
    }
}

} // namespace

INK_KERNEL(k_moe_gu) {
    moe_gu(arg<MoeArgs>(packed_args), W, A);
}

INK_KERNEL(k_moe_down) {
    moe_down<false>(arg<MoeArgs>(packed_args), W, PB, A, CS, 0);
}

// Same per-token workgroups as scalar GU/down, with grid.z equal to the chunk's token_count.
INK_KERNEL(k_moe_gu_batch) {
    const MoeBatchArgs batch = arg<MoeBatchArgs>(packed_args);
    moe_gu(batch.moe, W, batch.arena(A, blockIdx.z));
}

INK_KERNEL(k_moe_down_batch) {
    const MoeBatchArgs batch = arg<MoeBatchArgs>(packed_args);
    moe_down<true>(batch.moe, W, PB, batch.arena(A, blockIdx.z), CS, batch.sum_off);
}

// One token, E / 128 workgroups of 128 threads. The host launches in chronological order.
INK_KERNEL(k_moe_post_batch) {
    const MoeBatchArgs batch = arg<MoeBatchArgs>(packed_args);
    const uint row = blockIdx.x * blockDim.x + threadIdx.x;
    float *arena = batch.arena(A, 0);
    moe_post(batch.moe, PB, arena, CS, row, arena[batch.sum_off + row]);
}
