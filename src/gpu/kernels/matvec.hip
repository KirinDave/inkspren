// Inkling 2 Mini (inkling2_loop) decode matvec and MoE experts for ROCm/HIP.
//
// Port of k_mv, k_moe_gu and k_moe_down from kernels.metal. k_mv multiplies one pre-normalized
// activation by a chain of Q4_K, Q5_K, Q6_K, Q8_0 or BF16 matrix segments. Each segment selects W
// or PB and writes each output row straight out or through the short-conv + residual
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
#include "dense_dequant.h"
#include "verifier_prefix.h"
#include "routed_q4_scratch.h"

namespace {

using ink_quant::block_iq3_xxs;
using ink_quant::block_iq4_xs;
using ink_quant::block_q4_K;
using ink_quant::block_q5_0;
using ink_quant::block_q5_K;
using ink_quant::block_q6_K;
using ink_quant::block_q8_0;
using ink_quant::load_q8_pair;
using ink_quant::QK8_0;
using ink_quant::QK_K;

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
    const uint i = 64 * (lane / 8) + 4 * (lane % 8);
    for (int ib = 0; ib < nb; ++ib) {
        const float *v = x + ib * QK_K + i;
        for (int row = 0; row < NR; ++row) {
            ink_quant::load_q5k_lane(reinterpret_cast<const block_q5_K *>(w[row])[ib], lane, tile);
            for (int j = 0; j < 4; ++j) {
                sumf[row] += v[j] * tile[i + j];
                sumf[row] += v[j + 32] * tile[i + j + 32];
            }
        }
    }
}

#endif

template <class Block, int RHS>
__device__ __forceinline__ void lowbit_rhs(const uchar *row, int nb, const float *x, uint stride,
                                          uint lane, float (&acc)[RHS]) {
    const auto *blocks = reinterpret_cast<const Block *>(row);
    for (int b = 0; b < nb; ++b) {
        float w[8];
        ink_quant::lowbit_weights(blocks[b], lane * 8, __half2float(blocks[b].d), w);
        #pragma unroll
        for (int t = 0; t < RHS; ++t) {
            const float *v = x + b * QK_K + lane * 8 + t * stride;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) acc[t] = fmaf(w[i], v[i], acc[t]);
        }
    }
}

template <class Block, int NR>
__device__ __forceinline__ void dot_lowbit(const uchar *const *w, int nb, const float *x,
                                           uint lane, float *sum) {
    #pragma unroll
    for (int row = 0; row < NR; ++row) {
        float acc[1]{};
        lowbit_rhs<Block>(w[row], nb, x, 0, lane, acc);
        sum[row] = acc[0];
    }
}

template <int NR>
__device__ void dot_q8_0(const uchar *const *w, int nb, const float *x, uint lane, float *sumf) {
    const int pair = lane % 16;
    for (int ib = lane / 16; ib < nb; ib += 2) {
        const float2 v = *(const float2 *) (x + ib * QK8_0 + 2 * pair);
        for (int row = 0; row < NR; ++row) {
            const float2 q = load_q8_pair(w[row], ib, 2 * pair);
            sumf[row] += v.x * q.x + v.y * q.y;
        }
    }
}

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
static __device__ __forceinline__ void mv(const MvArgs &args, const uchar *W, const uchar *PB,
                                          float *A, float *CS, [[maybe_unused]] float *quant_tiles) {
    const uint tg = blockIdx.x, sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint si = 0;
    while (si + 1 < args.nseg && tg >= args.seg[si + 1].tg_start) si++;
    const Seg &S = args.seg[si];
    const uint row0 = (tg - S.tg_start) * MV_ROWS + sg * MV_NR;
    if (row0 < S.nrows) {
        const ulong wbase = ulong(S.w_hi) << 32 | S.w_lo;
        const uchar *base = S.weight_src == 1 ? PB : W;
        const uchar *wp[MV_NR];
        for (int rr = 0; rr < MV_NR; rr++) wp[rr] = base + wbase + (ulong) min(row0 + rr, S.nrows - 1) * S.row_bytes;
        float sumf[MV_NR] = {0.0f, 0.0f};
        const float *x = A + S.in_off;
        if (S.wtype == 12) dot_q4k<MV_NR>(wp, S.K / 256, x, lane, sumf);
#ifdef INK_ROCM_IQ3
        else if (S.wtype == 13) dot_q5k<MV_NR>(wp, S.K / QK_K, x, lane, quant_tiles + sg * QK_K, sumf);
#endif
        else if (S.wtype == 14) dot_q6k<MV_NR>(wp, S.K / 256, x, lane, sumf);
        else if (S.wtype == 18) dot_lowbit<block_iq3_xxs, MV_NR>(wp, S.K / QK_K, x, lane, sumf);
        else if (S.wtype == 23) dot_lowbit<block_iq4_xs, MV_NR>(wp, S.K / QK_K, x, lane, sumf);
        else if (S.wtype == 8) dot_q8_0<MV_NR>(wp, S.K / QK8_0, x, lane, sumf);
        else if (S.wtype == 30) dot_bf16<MV_NR>(wp, S.K, x, lane, sumf);
        else ink_trap();
        for (int rr = 0; rr < MV_NR; rr++) {
            const float y = simd_sum(sumf[rr]);
            if (lane == 0 && row0 + rr < S.nrows) mv_epilogue(S, row0 + rr, y, A, CS, PB);
        }
    }
}

INK_KERNEL(k_mv) {
    extern __shared__ float quant_tiles[];
    mv(arg<MvArgs>(packed_args), W, PB, A, CS, quant_tiles);
}

// Controlled B1 FFN only. Each router CTA independently normalizes the
// controller vector; CTA 0 also publishes it for the later expert consumer.
INK_KERNEL(k_ffn_norm_router) {
    const FfnRouterArgs args = arg<FfnRouterArgs>(packed_args);
    const Seg &S = args.router;
    const uint tid = threadIdx.x;
    const float r = rms_gain(A + args.ss_off, E / 32, 1e-6f);
    const float *w = (const float *) (PB + args.norm_w);
    alignas(16) __shared__ float x[E];
    for (uint i = tid; i < E; i += 128) {
        const float y = rms_weighted(A[S.in_off + i], r, w[i]);
        x[i] = y;
        if (blockIdx.x == 0) A[args.expert_x_off + i] = y;
    }
    __syncthreads();
    const uint lane = tid & 31;
    const uint row0 = blockIdx.x * MV_ROWS + (tid >> 5) * MV_NR;
    const uchar *wp[MV_NR];
    for (int rr = 0; rr < MV_NR; rr++) wp[rr] = PB + S.w_lo + (row0 + rr) * S.row_bytes;
    float sumf[MV_NR] = {};
    dot_bf16<MV_NR>(wp, E, x, lane, sumf);
    for (int rr = 0; rr < MV_NR; rr++) {
        const float y = simd_sum(sumf[rr]);
        if (lane == 0) A[S.out_off + row0 + rr] = y;
    }
}

// Grouped FFN controller-down only. Use the same workgroup and arithmetic per arena.
INK_KERNEL(k_mv_ffn_ctrl) {
    extern __shared__ float quant_tiles[];
    const MvArgs args = arg<MvArgs>(packed_args);
    mv(args, W, PB, A + blockIdx.y * args.tstride, CS, quant_tiles);
}

namespace {

// Each lane decodes its part of the weight tile once, keeping it in registers for
// all RHS arenas. The pair order, lane totals and wave reduction are those of dot_q8_0.
template <int RHS>
__device__ __forceinline__ void mv_q8_tile(const Seg &s, uint row0, uint stride, const uchar *base,
                                          const uchar *PB, float *A, float *CS, uint lane) {
    const uchar *w[MV_NR];
    for (int r = 0; r < MV_NR; ++r) {
        w[r] = base + ulong(min(row0 + r, s.nrows - 1)) * s.row_bytes;
    }
    const int pair = lane % 16;
    float sum[RHS][MV_NR] = {};
    for (int ib = lane / 16; ib < int(s.K / QK8_0); ib += 2) {
        float2 q[MV_NR];
        for (int r = 0; r < MV_NR; ++r) q[r] = load_q8_pair(w[r], ib, 2 * pair);
        const float *x = A + s.in_off + ib * QK8_0 + 2 * pair;
        #pragma unroll
        for (int t = 0; t < RHS; ++t) {
            const float2 v = *(const float2 *) (x + t * stride);
            for (int r = 0; r < MV_NR; ++r) sum[t][r] += v.x * q[r].x + v.y * q[r].y;
        }
    }
    #pragma unroll
    for (int t = 0; t < RHS; ++t) {
        for (int r = 0; r < MV_NR; ++r) {
            const float y = simd_sum(sum[t][r]);
            if (lane == 0 && row0 + r < s.nrows) mv_epilogue(s, row0 + r, y, A + t * stride, CS, PB);
        }
    }
}

} // namespace

INK_KERNEL(k_mv_q8_proj) {
    const auto batch = arg<MvQ8Args>(packed_args);
    const auto &args = batch.mv;
    uint si = 0;
    while (si + 1 < args.nseg && blockIdx.x >= args.seg[si + 1].tg_start) ++si;
    const Seg &s = args.seg[si];
    const uint row0 = (blockIdx.x - s.tg_start) * MV_ROWS + (threadIdx.x >> 5) * MV_NR;
    if (row0 >= s.nrows) return;
    constexpr uint tile_width = 8;
    const uint token = blockIdx.y * tile_width;
    const uint lane = threadIdx.x & 31;
    const uchar *base = (s.weight_src == 1 ? PB : W) + ((ulong(s.w_hi) << 32) | s.w_lo);
    // As in k_mv_ffn_ctrl, physical rows are addressed from the lowest arena.
    float *arena = A + token * args.tstride;
    switch (min(tile_width, batch.tokens - token)) {
        case 8: mv_q8_tile<8>(s, row0, args.tstride, base, PB, arena, CS, lane); break;
        case 7: mv_q8_tile<7>(s, row0, args.tstride, base, PB, arena, CS, lane); break;
        case 6: mv_q8_tile<6>(s, row0, args.tstride, base, PB, arena, CS, lane); break;
        case 5: mv_q8_tile<5>(s, row0, args.tstride, base, PB, arena, CS, lane); break;
        case 4: mv_q8_tile<4>(s, row0, args.tstride, base, PB, arena, CS, lane); break;
        case 3: mv_q8_tile<3>(s, row0, args.tstride, base, PB, arena, CS, lane); break;
        case 2: mv_q8_tile<2>(s, row0, args.tstride, base, PB, arena, CS, lane); break;
        case 1: mv_q8_tile<1>(s, row0, args.tstride, base, PB, arena, CS, lane); break;
    }
}

namespace {

// Same lane ownership, per-block arithmetic and wave sum as the generic
// projection. Only independent RHS are interleaved; scale Q6_K after its four sums.
template <int RHS>
__device__ __forceinline__ void q6k_rhs(const uchar *w, int nb, const float *x, uint stride,
                                       uint lane, float (&acc)[RHS]) {
    const int tid = lane / 2, ip = tid / 8, l0 = 4 * (tid % 8), is = 8 * ip + l0 / 16;
    for (int ib = lane % 2; ib < nb; ib += 2) {
        const auto &b = ((const block_q6_K *) w)[ib];
        const uchar *q1 = b.ql + 64 * ip + l0;
        const uchar *q2 = q1 + 32;
        const uchar *qh = b.qh + 32 * ip + l0;
        const int8_t *sc = b.scales + is;
        float sums[RHS][4] = {};
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float q0 = ((q1[l] & 0xF) | ((qh[l] & 0x03) << 4)) - 32;
            const float q1h = ((q2[l] & 0xF) | ((qh[l] & 0x0C) << 2)) - 32;
            const float q2h = ((q1[l] >> 4) | (qh[l] & 0x30)) - 32;
            const float q3 = ((q2[l] >> 4) | ((qh[l] & 0xC0) >> 2)) - 32;
            #pragma unroll
            for (int t = 0; t < RHS; ++t) {
                const float *v = x + ib * QK_K + 128 * ip + l0 + l + t * stride;
                sums[t][0] += v[0] * q0;
                sums[t][1] += v[32] * q1h;
                sums[t][2] += v[64] * q2h;
                sums[t][3] += v[96] * q3;
            }
        }
        const float d = __half2float(b.d);
        #pragma unroll
        for (int t = 0; t < RHS; ++t) {
            acc[t] += d * (sums[t][0] * sc[0] + sums[t][1] * sc[2] + sums[t][2] * sc[4] + sums[t][3] * sc[6]);
        }
    }
}

#ifdef INK_ROCM_IQ3
template <int RHS>
__device__ __forceinline__ void q5k_rhs(const uchar *w, int nb, const float *x, uint stride,
                                       uint lane, float *tile, float (&acc)[RHS]) {
    const uint i = 64 * (lane / 8) + 4 * (lane % 8);
    for (int ib = 0; ib < nb; ++ib) {
        ink_quant::load_q5k_lane(reinterpret_cast<const block_q5_K *>(w)[ib], lane, tile);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float lo = tile[i + j], hi = tile[i + j + 32];
            #pragma unroll
            for (int t = 0; t < RHS; ++t) {
                const float *v = x + ib * QK_K + i + j + t * stride;
                acc[t] += v[0] * lo;
                acc[t] += v[32] * hi;
            }
        }
    }
}

#endif

template <int RHS>
__device__ __forceinline__ void mv_qk_tile(const Seg &s, uint row0, uint stride, const uchar *base,
                                          float *arena, uint lane, [[maybe_unused]] float *tile) {
    for (uint row = row0; row < min(row0 + MV_NR, s.nrows); ++row) {
        const uchar *w = base + ulong(row) * s.row_bytes;
        const float *x = arena + s.in_off;
        float acc[RHS] = {};
        #ifdef INK_ROCM_IQ3
        if (s.wtype == 13) q5k_rhs(w, s.K / QK_K, x, stride, lane, tile, acc);
        else
        #endif
        if (s.wtype == 18) lowbit_rhs<block_iq3_xxs>(w, s.K / QK_K, x, stride, lane, acc);
        else if (s.wtype == 23) lowbit_rhs<block_iq4_xs>(w, s.K / QK_K, x, stride, lane, acc);
        else q6k_rhs(w, s.K / QK_K, x, stride, lane, acc);
        #pragma unroll
        for (int t = 0; t < RHS; ++t) {
            const float y = simd_sum(acc[t]);
            if (lane == 0) arena[t * stride + s.out_off + row] = y;
        }
    }
}


#ifdef INK_ROCM_IQ3
struct VerifyQ5Head {
    uint weight_lo, weight_hi, row_bytes, nrows, k;
    uint input, stride, logits, extra_logits, width;
};
static_assert(sizeof(VerifyQ5Head) == 40);

template <int RHS>
__device__ __forceinline__ void verify_q5_head(VerifyQ5Head a, const uchar *W, float *A, float *tiles) {
    const uint sg = threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint first = blockIdx.x * MV_ROWS + sg * MV_NR;
    const auto *base = W + ((ulong(a.weight_hi) << 32) | a.weight_lo);
    for (uint row = first; row < min(first + MV_NR, a.nrows); ++row) {
        float sums[RHS] = {};
        q5k_rhs(base + ulong(row) * a.row_bytes, a.k / QK_K, A + a.input,
                a.stride, lane, tiles + sg * QK_K, sums);
        #pragma unroll
        for (int t = 0; t < RHS; ++t) {
            const float sum = simd_sum(sums[t]);
            if (lane == 0) {
                const uint dst = t == 0 ? a.logits : a.extra_logits + (t - 1) * a.nrows;
                A[dst + row] = sum;
            }
        }
    }
}
#endif

} // namespace

#ifdef INK_ROCM_IQ3
INK_KERNEL(k_verify_q5_head) {
    extern __shared__ float tiles[];
    const auto a = arg<VerifyQ5Head>(packed_args);
    switch (a.width) {
        case 4: verify_q5_head<4>(a, W, A, tiles); break;
        case 5: verify_q5_head<5>(a, W, A, tiles); break;
        case 6: verify_q5_head<6>(a, W, A, tiles); break;
        case 7: verify_q5_head<7>(a, W, A, tiles); break;
        case 8: verify_q5_head<8>(a, W, A, tiles); break;
    }
}
#endif

INK_KERNEL(k_mv_qk_proj) {
    extern __shared__ float quant_tiles[];
    const auto batch = arg<MvQ8Args>(packed_args);
    const auto &args = batch.mv;
    uint si = 0;
    while (si + 1 < args.nseg && blockIdx.x >= args.seg[si + 1].tg_start) ++si;
    const Seg &s = args.seg[si];
    const uint sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint row0 = (blockIdx.x - s.tg_start) * MV_ROWS + sg * MV_NR;
    if (row0 >= s.nrows) return;
    const uint token = blockIdx.y * 4;
    const uchar *base = (s.weight_src == 1 ? PB : W) + ((ulong(s.w_hi) << 32) | s.w_lo);
    float *arena = A + token * args.tstride;
    float *tile = quant_tiles + sg * QK_K;
    switch (min(4u, batch.tokens - token)) {
        case 4: mv_qk_tile<4>(s, row0, args.tstride, base, arena, lane, tile); break;
        case 3: mv_qk_tile<3>(s, row0, args.tstride, base, arena, lane, tile); break;
        case 2: mv_qk_tile<2>(s, row0, args.tstride, base, arena, lane, tile); break;
        case 1: mv_qk_tile<1>(s, row0, args.tstride, base, arena, lane, tile); break;
    }
}

namespace {

#define GU_NSG 4

// One wave computes gate row i and up row i of one expert -> SiTU.
template <bool Direct = false>
__device__ __forceinline__ void moe_gu(const MoeArgs &a, const uchar *W, float *A,
                                       uint k, const HotWeights *hot = nullptr) {
    const uint sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = (int) A[a.sel_off + k];
    const uint i = blockIdx.x * GU_NSG + sg;
    const ulong base = (ulong(a.gu_hi) << 32 | a.gu_lo) + (ulong) e * a.gu_expert_bytes;
    const uchar *expert = W + base;
    if constexpr (Direct) expert = hot->expert(expert, e, a.gu_expert_bytes, hot->gu_lo, hot->gu_hi);
    const uchar *wp[2] = { expert + (ulong) i * a.gu_row_bytes,
                           expert + (ulong) (FF + i) * a.gu_row_bytes };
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
    moe_post_channel(h, w, A[a.res_off + row], A + a.out_off + row, y);
}

// Down projection for all TOPK experts at once + weighted sum. Q8_0 or Q5_0 rows (K = FF);
// lane handles (expert, block) items f = lane + 32*s (TOPK*36 = 288 = 9*32).
#define DN_NSG 2
#define DN_NR  2

template <bool StoreSum, bool Direct = false>
__device__ __forceinline__ void moe_down(const MoeArgs &a, const uchar *W, const uchar *PB,
                                         float *A, float *CS, uint sum_off,
                                         const HotWeights *hot = nullptr) {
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
        const uchar *expert = W + base + (ulong) e * a.dn_expert_bytes;
        if constexpr (Direct) expert = hot->expert(expert, e, a.dn_expert_bytes, hot->dn_lo, hot->dn_hi);
        down_rows<DN_NR>(expert, row0, a.dn_row_bytes, a.dn_type, b, xv, A[a.sel_off + TOPK + k], acc);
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
    moe_gu(arg<MoeArgs>(packed_args), W, A, blockIdx.y);
}

INK_KERNEL(k_moe_down) {
    moe_down<false>(arg<MoeArgs>(packed_args), W, PB, A, CS, 0);
}

// Same per-token workgroups as scalar GU/down, with grid.z equal to the chunk's token_count.
INK_KERNEL(k_moe_gu_batch) {
    const MoeBatchArgs batch = arg<MoeBatchArgs>(packed_args);
    moe_gu(batch.moe, W, batch.arena(A, blockIdx.z), blockIdx.y);
}

extern "C" __global__ __launch_bounds__(128) void k_q4_route_sparse(const uchar *W, float *A,
    HotArgs<MoeBatchArgs> args, uint *scratch) {
    const auto &batch = args.moe;
    const ink_routed_q4::Scratch work{scratch, batch.token_count};
    for (uint j = blockIdx.y; j < work.total()[0]; j += gridDim.y) {
        const uint a = work.sparse()[j];
        moe_gu<true>(batch.moe, W, batch.arena(A, a / TOPK), a % TOPK, &args.hot);
    }
}

INK_KERNEL(k_moe_down_batch) {
    const MoeBatchArgs batch = arg<MoeBatchArgs>(packed_args);
    moe_down<true>(batch.moe, W, PB, batch.arena(A, blockIdx.z), CS, batch.sum_off);
}

INK_KERNEL(k_moe_gu_hot) {
    const auto args = arg<HotArgs<MoeArgs>>(packed_args);
    moe_gu<true>(args.moe, W, A, blockIdx.y, &args.hot);
}

INK_KERNEL(k_moe_down_hot) {
    const auto args = arg<HotArgs<MoeArgs>>(packed_args);
    moe_down<false, true>(args.moe, W, PB, A, CS, 0, &args.hot);
}

INK_KERNEL(k_moe_gu_batch_hot) {
    const auto args = arg<HotArgs<MoeBatchArgs>>(packed_args);
    moe_gu<true>(args.moe.moe, W, args.moe.arena(A, blockIdx.z), blockIdx.y, &args.hot);
}

INK_KERNEL(k_moe_down_batch_hot) {
    const auto args = arg<HotArgs<MoeBatchArgs>>(packed_args);
    moe_down<true, true>(args.moe.moe, W, PB, args.moe.arena(A, blockIdx.z), CS, args.moe.sum_off, &args.hot);
}

// One token, E / 128 workgroups of 128 threads. The host launches in chronological order.
INK_KERNEL(k_moe_post_batch) {
    const MoeBatchArgs batch = arg<MoeBatchArgs>(packed_args);
    const uint row = blockIdx.x * blockDim.x + threadIdx.x;
    float *arena = batch.arena(A, 0);
    moe_post(batch.moe, PB, arena, CS, row, arena[batch.sum_off + row]);
}

// A thread owns one channel, keeping its oldest-to-newest taps through the whole chunk.
template<bool Prefix>
__device__ __forceinline__ void moe_post_chunk(const MoeBatchArgs &batch, const uchar *PB,
                                              float *A, float *CS, VerifierPrefix prefix = {}) {
    const MoeArgs &a = batch.moe;
    const uint row = blockIdx.x * blockDim.x + threadIdx.x;
    float *h = CS + a.cs_off + row * 3;
    const float *w = (const float *) (PB + a.convw_off) + row * 4;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    for (uint token = 0; token < batch.token_count; ++token) {
        float *arena = batch.arena(A, token);
        const float y = arena[batch.sum_off + row];
        const float conv = moe_post_conv(w, h0, h1, h2, y);
        h0 = h1; h1 = h2; h2 = y;
        if constexpr (Prefix) {
            if (prefix && token == 0) prefix.first(a.cs_off / 3 + row, y);
            if (token + 1 == prefix.keep) { h[0] = h0; h[1] = h1; h[2] = h2; }
        }
        arena[a.out_off + row] = moe_post_output(arena[a.res_off + row], y, conv);
    }
    if (!Prefix || !prefix.keep) { h[0] = h0; h[1] = h1; h[2] = h2; }
}
INK_KERNEL(k_moe_post_chunk) {
    moe_post_chunk<false>(arg<MoeBatchArgs>(packed_args), PB, A, CS);
}
INK_KERNEL(k_moe_post_chunk_prefix) {
    moe_post_chunk<true>(arg<MoeBatchArgs>(packed_args), PB, A, CS, VerifierPrefix::read(packed_args));
}
