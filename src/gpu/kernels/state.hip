// Inkling 2 Mini decode state-path kernels: HIP port of the k_embed / k_mix / k_norm / k_ctrl_apply /
// k_topk / k_argmax1 / k_argmax2 kernels from src/kernels.metal (source of truth; edit both together).
// Buffers: W = mmapped GGUF (quantized weights), PB = small f32 params + bf16 matrices, A = f32 activation
// arena, KV = K/V cache, CS = f32 conv state, toks = token ids. Arguments arrive packed in ArgPack.
// Arg structs mirror the repr(C) layouts in src/engine.rs exactly (sizes asserted below).
// "simdgroup" = 32 lanes (wave32): sg = threadIdx.x / 32, lane = threadIdx.x % 32.

#include "decode_common.h"
#include "whole_decode.h"
#include "dense_dequant.h"

struct EmbedArgs { uint emb_lo, emb_hi, row_bytes, norm_off, out0, out1, tok_index; float eps; };

// pad_t is ntok in engine.rs; hcopy/hout/hstride/nof32 are prefill-batch fields, unused here.
struct MixJob { uint nS, nQ; uint s_off[6]; int q_off; uint out_off[4]; int norm_off[4]; float eps; uint tstride;
                int ncopy[4][3]; uint pad_t; int hcopy[4][3]; int hout[4]; uint hstride, nof32; };

struct NormJob { uint in_off, out_off, w_off, ss_off; };
struct NormArgs { uint n, nparts; float eps; uint tstride; NormJob job[4]; };

struct CtrlJob { uint u_off, m_off, d_off, out_off, gain_off, forget_off, res_out, ss_off; int norm_w; uint ctr; };
struct CtrlArgs { uint nC; uint tstride; uint pad1, pad2; CtrlJob job[4]; };

struct ArgmaxArgs { uint logits_off, n, part_off, nparts, out_index; uint pad0, pad1, pad2; };

static_assert(sizeof(EmbedArgs) == 32);
static_assert(sizeof(MixJob) == 200);
static_assert(sizeof(NormArgs) == 80);
static_assert(sizeof(CtrlArgs) == 176);
static_assert(sizeof(ArgmaxArgs) == 32);

// q4_K sub-block scale / minimum pair for sub-block j (scale_min_k4 in kernels.metal)
__device__ __forceinline__ void scale_min_k4(int j, const uchar * q, float & sc, float & m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// ---------------------------------------------------------------------------------------------
// embedding lookup (Q4_K row) + RMSNorm(token_embd_norm). 256 threads, one TG per token.

__device__ __forceinline__ void embed_q4(const EmbedArgs &a, const uchar *W, const uchar *PB,
                                         float *A, uint tok, int t, float *sh) {
    const uint tid = threadIdx.x, sg = tid / 32, lane = tid % 32;
    const ulong off = ((ulong) a.emb_hi << 32 | a.emb_lo) + (ulong) t * a.row_bytes;
    const ink_quant::block_q4_K * row = (const ink_quant::block_q4_K *) (W + off);
    float v[9];
    float ss = 0.0f;
    for (int k = 0; k < 9; k++) {
        const int j = tid, pair = j / 64, l = j % 64;
        const ink_quant::block_q4_K & b = row[k];
        const int sub = pair * 2 + (l >= 32 ? 1 : 0);
        const uchar q = b.qs[pair * 32 + (l & 31)];
        const int qv = l >= 32 ? (q >> 4) : (q & 0xF);
        float sc, m;
        scale_min_k4(sub, b.scales, sc, m);
        v[k] = __half2float(b.d) * sc * qv - __half2float(b.dmin) * m;
        ss += v[k] * v[k];
    }
    ss = tg_sum(ss, sh, sg, lane, 8);
    const float r = rsqrtf(ss / E + a.eps);
    const float * w = (const float *) (PB + a.norm_off);
    for (int k = 0; k < 9; k++) {
        const int i = tid + k * 256;
        const float o = v[k] * r * w[i];
        A[a.out0 + tok * E + i] = o;
        A[a.out1 + tok * E + i] = o;
    }
}

INK_KERNEL(k_embed) {
    const EmbedArgs a = arg<EmbedArgs>(packed_args);
    __shared__ float sh[32];
    const uint tok = blockIdx.x;
    embed_q4(a, W, PB, A, tok, toks[a.tok_index + tok], sh);
}

#if defined(__HIP_PLATFORM_AMD__)
struct VerifyEmbed { EmbedArgs embed; uint meta[2], proposals[2], table[2]; };
static_assert(sizeof(VerifyEmbed) == sizeof(EmbedArgs) + 24);

INK_KERNEL(k_verify_embed) {
    const auto args = arg<VerifyEmbed>(packed_args);
    const uint row = args.embed.tok_index;
    const uint pos = (&whole_meta(args.meta[0], args.meta[1]))[row].pos;
    const uint64_t proposals = (uint64_t(args.proposals[1]) << 32) | args.proposals[0];
    const uint64_t table = (uint64_t(args.table[1]) << 32) | args.table[0];
    const int id = reinterpret_cast<const int *>(proposals)[row];
    if (threadIdx.x == 0) toks[pos] = id;
    __shared__ float sh[32];
    embed_q4(args.embed, reinterpret_cast<const uchar *>(table), PB, A, 0, id, sh);
}
struct VerifyProposalArgs { uint source[2], proposals[2], receipt[2], root, eos, width, vocab; };
static_assert(sizeof(VerifyProposalArgs) == 40);

template<class T> __device__ inline T *verify_ptr(const uint (&address)[2]) {
    return reinterpret_cast<T *>((uint64_t(address[1]) << 32) | address[0]);
}

INK_KERNEL(k_verify_pack) {
    const auto args = arg<VerifyProposalArgs>(packed_args);
    const auto *source = verify_ptr<const uint>(args.source);
    auto *out = verify_ptr<uint>(args.proposals);
    auto *receipt = verify_ptr<uint>(args.receipt);
    out[0] = args.root;
    uint valid = args.width;
    for (uint i = 0; i < 7; ++i) {
        const uint id = source[i];
        receipt[i] = id;
        if (i + 1 < args.width) {
            if ((id == args.eos || id >= args.vocab) && valid == args.width) valid = i + 1;
            out[i + 1] = i + 1 < valid ? id : args.root;
        }
    }
    receipt[7] = valid;
}

struct VerifyCollectArgs { uint receipt[2], pos, width; };
static_assert(sizeof(VerifyCollectArgs) == 16);

INK_KERNEL(k_verify_collect) {
    const auto args = arg<VerifyCollectArgs>(packed_args);
    auto *receipt = verify_ptr<uint>(args.receipt);
    const uint i = threadIdx.x;
    if (i < args.width) receipt[8 + i] = toks[args.pos + i + 1];
}
#endif

// ---------------------------------------------------------------------------------------------
INK_KERNEL(k_embed_iq4_xs) {
    const EmbedArgs a = arg<EmbedArgs>(packed_args);
    const uint tok = blockIdx.x, tid = threadIdx.x, sg = tid / 32, lane = tid % 32;
    __shared__ float sh[32];
    const int t = toks[a.tok_index + tok];
    const ulong off = ((ulong) a.emb_hi << 32 | a.emb_lo) + (ulong) t * a.row_bytes;
    const auto *row = reinterpret_cast<const ink_quant::block_iq4_xs *>(W + off);
    float values[E / 256];
    float ss = 0.0f;
    for (uint k = 0; k < E / 256; ++k) {
        const auto *block = reinterpret_cast<const uint8_t *>(row + k);
        const float scale = ink_quant::iq4_xs_scale(block, tid / 32, __half2float(row[k].d));
        values[k] = scale * ink_quant::iq4_xs_level(block, tid);
        ss += values[k] * values[k];
    }
    const float r = rsqrtf(tg_sum(ss, sh, sg, lane, 8) / E + a.eps);
    const float *norm = reinterpret_cast<const float *>(PB + a.norm_off);
    for (uint k = 0; k < E / 256; ++k) {
        const uint i = k * 256 + tid;
        const float value = values[k] * r * norm[i];
        A[a.out0 + tok * E + i] = value;
        A[a.out1 + tok * E + i] = value;
    }
}

struct EmbedBatchArgs {
    uint row_bytes, norm_off, out0, arena_stride, tokens;
    float eps;
};
static_assert(sizeof(EmbedBatchArgs) == 24);

// Batched prefill embedding: grid = (tokens, 1, 1), block = 256.
// Tile row `tile` lives at W + tile * row_bytes and writes to arena row (tokens - 1 - tile).
INK_KERNEL(k_embed_batch) {
    const auto a = arg<EmbedBatchArgs>(packed_args);
    const uint tile = blockIdx.x;
    if (tile >= a.tokens) return;
    const uint tid = threadIdx.x, sg = tid / 32, lane = tid % 32;
    __shared__ float sh[32];
    const auto *row = reinterpret_cast<const ink_quant::block_q4_K *>(W + ulong(tile) * a.row_bytes);
    float v[9];
    float ss = 0.0f;
    for (int k = 0; k < 9; ++k) {
        const int j = tid, pair = j / 64, l = j % 64;
        const ink_quant::block_q4_K &b = row[k];
        const int sub = pair * 2 + (l >= 32 ? 1 : 0);
        const uchar q = b.qs[pair * 32 + (l & 31)];
        const int qv = l >= 32 ? (q >> 4) : (q & 0xF);
        float sc, m;
        scale_min_k4(sub, b.scales, sc, m);
        v[k] = __half2float(b.d) * sc * qv - __half2float(b.dmin) * m;
        ss += v[k] * v[k];
    }
    const float r = rsqrtf(tg_sum(ss, sh, sg, lane, 8) / E + a.eps);
    const float *w = reinterpret_cast<const float *>(PB + a.norm_off);
    float *dst = A + size_t(a.tokens - 1u - tile) * a.arena_stride + a.out0;
    for (int k = 0; k < 9; ++k) {
        const int i = tid + k * 256;
        dst[i] = v[k] * r * w[i];
    }
}

INK_KERNEL(k_embed_iq4_xs_batch) {
    const auto a = arg<EmbedBatchArgs>(packed_args);
    const uint tile = blockIdx.x;
    if (tile >= a.tokens) return;
    const uint tid = threadIdx.x, sg = tid / 32, lane = tid % 32;
    __shared__ float sh[32];
    const auto *row = reinterpret_cast<const ink_quant::block_iq4_xs *>(W + ulong(tile) * a.row_bytes);
    float values[E / 256];
    float ss = 0.0f;
    for (uint k = 0; k < E / 256; ++k) {
        const auto *block = reinterpret_cast<const uint8_t *>(row + k);
        const float scale = ink_quant::iq4_xs_scale(block, tid / 32, __half2float(row[k].d));
        values[k] = scale * ink_quant::iq4_xs_level(block, tid);
        ss += values[k] * values[k];
    }
    const float r = rsqrtf(tg_sum(ss, sh, sg, lane, 8) / E + a.eps);
    const float *norm = reinterpret_cast<const float *>(PB + a.norm_off);
    float *dst = A + size_t(a.tokens - 1u - tile) * a.arena_stride + a.out0;
    for (uint k = 0; k < E / 256; ++k) {
        const uint i = k * 256 + tid;
        dst[i] = values[k] * r * norm[i];
    }
}

// depth attention ("block attention residuals"): out_q = sum_i softmax_i(q . n_i / sqrt(E)) n_i, n_i = rmsnorm(s_i)
// optionally followed by RMSNorm with a weight. q_off < 0: identity (out = raw s_0). One TG per job, 768 threads.

INK_KERNEL(k_mix) {
    // jobs are packed contiguously in the ArgPack: one MixJob per grid.x block
    const MixJob J = arg<MixJob>(packed_args, blockIdx.x);
    const uint tid = threadIdx.x, sg = threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint toff = blockIdx.y * J.tstride;
    // 768 threads, 3 channels per thread; all register arrays statically indexed (no spills)
    __shared__ float part[24][32];
    __shared__ float red[32];
    __shared__ float sh2[24][4];
    const uint nS = J.nS, nQ = J.nQ;
    float s[6][3];
    #pragma unroll
    for (uint i = 0; i < 6; i++) {
        #pragma unroll
        for (int k = 0; k < 3; k++) s[i][k] = i < nS ? A[J.s_off[i] + toff + tid + k * 768] : 0.0f;
    }
    float o[4][3];
    if (J.q_off < 0) {
        #pragma unroll
        for (int k = 0; k < 3; k++) { o[0][k] = s[0][k]; o[1][k] = o[2][k] = o[3][k] = 0; }
    } else {
        const float * Q = (const float *) (PB + J.q_off);
        float qv[4][3];
        #pragma unroll
        for (uint q = 0; q < 4; q++) {
            #pragma unroll
            for (int k = 0; k < 3; k++) qv[q][k] = q < nQ ? Q[q * E + tid + k * 768] : 0.0f;
        }
        // v index: i*5 + 0 -> ss_i ; i*5 + 1 + q -> dot_iq
        #pragma unroll
        for (uint i = 0; i < 6; i++) {
            float ss = 0, d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            #pragma unroll
            for (int k = 0; k < 3; k++) { ss += s[i][k] * s[i][k]; d0 += s[i][k] * qv[0][k]; d1 += s[i][k] * qv[1][k]; d2 += s[i][k] * qv[2][k]; d3 += s[i][k] * qv[3][k]; }
            ss = simd_sum(ss); d0 = simd_sum(d0); d1 = simd_sum(d1); d2 = simd_sum(d2); d3 = simd_sum(d3);
            if (lane == 0) { part[sg][i * 5 + 0] = ss; part[sg][i * 5 + 1] = d0; part[sg][i * 5 + 2] = d1; part[sg][i * 5 + 3] = d2; part[sg][i * 5 + 4] = d3; }
        }
        __syncthreads();
        if (tid < 30) { float t = 0; for (int g = 0; g < 24; g++) t += part[g][tid]; red[tid] = t; }
        __syncthreads();
        float rr[6];
        #pragma unroll
        for (uint i = 0; i < 6; i++) rr[i] = rsqrtf(red[i * 5] / E + 1e-6f);
        #pragma unroll
        for (uint q = 0; q < 4; q++) {
            float sc[6], mx = -INFINITY;
            #pragma unroll
            for (uint i = 0; i < 6; i++) { sc[i] = i < nS ? rr[i] * red[i * 5 + 1 + q] * (1.0f / 48.0f) : -INFINITY; mx = max(mx, sc[i]); }
            float den = 0;
            #pragma unroll
            for (uint i = 0; i < 6; i++) { sc[i] = i < nS ? expf(sc[i] - mx) : 0.0f; den += sc[i]; }
            #pragma unroll
            for (uint i = 0; i < 6; i++) sc[i] = sc[i] / den * rr[i];
            #pragma unroll
            for (int k = 0; k < 3; k++) { float acc = 0; for (uint i = 0; i < 6; i++) acc += sc[i] * s[i][k]; o[q][k] = acc; }
        }
    }
    const uint nOut = J.q_off < 0 ? 1 : nQ;
    // optional RMSNorm per output: one reduction round for all outputs
    float ssq[4];
    #pragma unroll
    for (uint q = 0; q < 4; q++) { float t = 0; for (int k = 0; k < 3; k++) t += o[q][k] * o[q][k]; ssq[q] = simd_sum(t); }
    if (lane == 0) for (int q = 0; q < 4; q++) sh2[sg][q] = ssq[q];
    __syncthreads();
    #pragma unroll
    for (uint q = 0; q < 4; q++) {
        if (q >= nOut) break;
        float t = 0; for (int g = 0; g < 24; g++) t += sh2[g][q];
        // plain RMSNorm copies (eps 1e-6, no weight) for the loop controllers' inputs
        const float rn = rsqrtf(t / E + 1e-6f);
        for (int c = 0; c < 3; c++) if (J.ncopy[q][c] >= 0) for (int k = 0; k < 3; k++) A[J.ncopy[q][c] + toff + tid + k * 768] = o[q][k] * rn;
        if (J.norm_off[q] >= 0) {
            const float r = rsqrtf(t / E + J.eps);
            const float * w = (const float *) (PB + J.norm_off[q]);
            for (int k = 0; k < 3; k++) A[J.out_off[q] + toff + tid + k * 768] = o[q][k] * r * w[tid + k * 768];
        } else {
            for (int k = 0; k < 3; k++) A[J.out_off[q] + toff + tid + k * 768] = o[q][k];
        }
    }
}

// ---------------------------------------------------------------------------------------------
// RMSNorm of up to 4 vectors from precomputed partial sums of squares (written by k_ctrl_apply). 256 threads,
// one TG per vector.

INK_KERNEL(k_norm) {
    const NormArgs a = arg<NormArgs>(packed_args);
    const NormJob J = a.job[blockIdx.x];
    const uint tok = blockIdx.y, toff = tok * a.tstride;
    const uint tid = threadIdx.x;
    const float r = rms_gain(A + J.ss_off + toff, a.nparts, a.eps);
    const float * w = (const float *) (PB + J.w_off);
    for (uint i = tid; i < E; i += 256) A[J.out_off + toff + i] = rms_weighted(A[J.in_off + toff + i], r, w[i]);
}

// ---------------------------------------------------------------------------------------------
// loop controller: out = u*(1 - tanh(F.g)) + tanh(G.g)*m ; G,F: E x 64 bf16. 8 lanes per channel;
// 256-thread TG = 32 channels. Writes the unnormalized out and per-TG partial sums of squares to ss_off
// (for k_norm in a separate dispatch); unlike the Metal original there is no last-TG normalization here.

INK_KERNEL(k_ctrl_apply) {
    const CtrlArgs a = arg<CtrlArgs>(packed_args);
    const uint tg = blockIdx.x, tok = blockIdx.z, toff = tok * a.tstride;
    const uint tid = threadIdx.x, sg = threadIdx.x / 32, lane = threadIdx.x % 32;
    __shared__ float sh[32];
    const CtrlJob J = a.job[blockIdx.y];
    const uint ch = tg * 32 + sg * 4 + lane / 8;
    const uint p = lane % 8;
    float g[8];
    for (int i = 0; i < 8; i++) g[i] = A[J.out_off + toff + p * 8 + i];
    auto q8_dot8 = [&](uint off) -> float {
        const auto *blk = reinterpret_cast<const ink_quant::block_q8_0 *>(
            PB + off + size_t(ch) * 68u + (p >> 2) * 34u);
        const float d = __half2float(blk->d);
        int8_t q[8];
        ink_memcpy(q, blk->qs + (p & 3u) * 8u, 8);
        return (q[0] * g[0] + q[1] * g[1] + q[2] * g[2] + q[3] * g[3] +
                q[4] * g[4] + q[5] * g[5] + q[6] * g[6] + q[7] * g[7]) * d;
    };
    float dg = q8_dot8(J.gain_off);
    float df = q8_dot8(J.forget_off);
    dg += simd_shuffle_xor(dg, 1); dg += simd_shuffle_xor(dg, 2); dg += simd_shuffle_xor(dg, 4);
    df += simd_shuffle_xor(df, 1); df += simd_shuffle_xor(df, 2); df += simd_shuffle_xor(df, 4);
    float o = 0;
    if (p == 0) {
        const float u = A[J.u_off + toff + ch], m = A[J.m_off + toff + ch];
        o = u - tanhf(df) * u + tanhf(dg) * m;
        A[J.res_out + toff + ch] = o;
    }
    const float ss = tg_sum(o * o, sh, sg, lane, 8);
    if (tid == 0) A[J.ss_off + toff + tg] = ss;
}

// ---------------------------------------------------------------------------------------------
// top-k over NEXP router logits (sigmoid scores + selection bias), normalized weights * wscale. one wave32.

static __device__ __forceinline__ void topk(const MoeArgs &a, float *A, const uchar *PB) {
    const uint lane = threadIdx.x;
    const float * lg = A + a.logits_off;
    const float * bias = (const float *) (PB + a.bias_off);
    float pr[4], sel[4];
    for (int i = 0; i < 4; i++) { const int e = lane * 4 + i; pr[i] = sigm(lg[e]); sel[i] = pr[i] + bias[e]; }
    float wsum = 0, myw = 0; int myid = 0;
    for (int k = 0; k < TOPK; k++) {
        float bv = sel[0]; int bi = 0;
        for (int i = 1; i < 4; i++) if (sel[i] > bv) { bv = sel[i]; bi = i; }
        const float mv = simd_max(bv);
        const int win = simd_min((bv == mv) ? (int) (lane * 4 + bi) : 1 << 20);
        const float pw = simd_shuffle(pr[win % 4], win / 4);
        if ((int) (lane * 4 + bi) == win) sel[bi] = -INFINITY;
        if (lane == (uint) k) { myid = win; myw = pw; }
        wsum += pw;
    }
    if (lane < TOPK) {
        A[a.sel_off + lane] = (float) myid;
        A[a.sel_off + TOPK + lane] = myw / (wsum + 1e-20f) * a.wscale;
    }
}

INK_KERNEL(k_topk) {
    topk(arg<MoeArgs>(packed_args), A, PB);
}

INK_KERNEL(k_topk_batch) {
    const MoeBatchArgs args = arg<MoeBatchArgs>(packed_args);
    topk(args.moe, A + blockIdx.y * args.arena_stride, PB);
}

// ---------------------------------------------------------------------------------------------
// argmax over the vocab logits: k_argmax1 (1024-thread TGs) writes per-TG (max, index) pairs to A,
// k_argmax2 (one wave32) reduces them and writes the winning token to toks[out_index].

INK_KERNEL(k_argmax1) {
    const ArgmaxArgs a = arg<ArgmaxArgs>(packed_args);
    const uint tg = blockIdx.x, ntg = gridDim.x;
    const uint tid = threadIdx.x, sg = threadIdx.x / 32, lane = threadIdx.x % 32;
    __shared__ float bv[32];
    __shared__ int bi[32];
    float best = -INFINITY; int idx = 0;
    for (uint i = tg * 1024 + tid; i < a.n; i += ntg * 1024) { const float v = A[a.logits_off + i]; if (v > best) { best = v; idx = i; } }
    const float m = simd_max(best);
    int c = best == m ? idx : 0x7fffffff; c = simd_min(c);
    if (lane == 0) { bv[sg] = m; bi[sg] = c; }
    __syncthreads();
    if (sg == 0) {
        float v = bv[lane]; int ii = bi[lane];
        const float m2 = simd_max(v);
        int c2 = v == m2 ? ii : 0x7fffffff; c2 = simd_min(c2);
        if (lane == 0) { A[a.part_off + 2 * tg] = m2; A[a.part_off + 2 * tg + 1] = as_type<float>(c2); }
    }
}

__device__ __forceinline__ int argmax2(const float *A, ArgmaxArgs a) {
    const uint lane = threadIdx.x;
    float best = -INFINITY; int idx = 0x7fffffff;
    for (uint i = lane; i < a.nparts; i += 32) {
        const float v = A[a.part_off + 2 * i]; const int ii = as_type<int>(A[a.part_off + 2 * i + 1]);
        if (v > best || (v == best && ii < idx)) { best = v; idx = ii; }
    }
    const float m = simd_max(best);
    int c = best == m ? idx : 0x7fffffff; c = simd_min(c);
    return c;
}

INK_KERNEL(k_argmax2) {
    const ArgmaxArgs a = arg<ArgmaxArgs>(packed_args);
    const int c = argmax2(A, a);
    if (threadIdx.x == 0) toks[a.out_index] = c;
}

#ifdef __HIP_PLATFORM_AMD__
struct DraftTapArgs { uint src, stride, rows, tap, dst_lo, dst_hi; };
static_assert(sizeof(DraftTapArgs) == 24);

INK_KERNEL(k_draft_tap) {
    const auto a = arg<DraftTapArgs>(packed_args);
    auto *dst = reinterpret_cast<uint16_t *>((uint64_t(a.dst_hi) << 32) | a.dst_lo);
    const uint row = blockIdx.y, lane = blockIdx.x * blockDim.x + threadIdx.x;
    const uint bits = as_type<uint>(A[a.src + (a.rows - 1 - row) * a.stride + lane]);
    const uint rounded = bits + 0x7fffu + ((bits >> 16) & 1u);
    dst[(row * 4 + a.tap) * E + lane] = static_cast<uint16_t>(rounded >> 16);
}

struct WholeArgmaxArgs { ArgmaxArgs argmax; uint meta_lo, meta_hi; };
static_assert(sizeof(WholeArgmaxArgs) == 40);

INK_KERNEL(k_whole_argmax2) {
    const auto args = arg<WholeArgmaxArgs>(packed_args);
    const int c = argmax2(A, args.argmax);
    if (threadIdx.x == 0) toks[whole_meta(args.meta_lo, args.meta_hi).pos + 1] = c;
}
#endif

INK_KERNEL(k_gather_routes) {
    const auto args = arg<MoeBatchArgs>(packed_args);
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= args.token_count * TOPK) return;
    const uint row = i / TOPK;
    A[args.sum_off + i] = args.arena(A, row)[args.moe.sel_off + i % TOPK];
}

struct RingXferArgs {
    uint ring_lo, ring_hi;
    uint ring_row_stride;
    uint ring_vec_off;
    uint arena_stride;
    uint arena_vec_off;
    uint rows;
    uint mode; // 0 = ring -> A, 1 = A -> ring, 2 = A[arena_vec_off] -> A[ring_vec_off + k*E]
    uint count;
};
static_assert(sizeof(RingXferArgs) == 36);

INK_KERNEL(k_ring_xfer) {
    const auto a = arg<RingXferArgs>(packed_args);
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint k = blockIdx.y;
    const uint r = blockIdx.z;
    if (i >= E || k >= a.count || r >= a.rows) return;
    if (a.mode == 2u) {
        const size_t base = size_t(r) * a.arena_stride;
        A[base + a.ring_vec_off + k * E + i] = A[base + a.arena_vec_off + i];
        return;
    }
    auto *ring = reinterpret_cast<float *>((uint64_t(a.ring_hi) << 32) | a.ring_lo);
    float *rptr = ring + size_t(r) * a.ring_row_stride + a.ring_vec_off + k * E + i;
    float *aptr = A + size_t(r) * a.arena_stride + a.arena_vec_off + k * E + i;
    if (a.mode == 1u) {
        *rptr = *aptr;
    } else {
        *aptr = *rptr;
    }
}

// ---------------------------------------------------------------------------------------------
// Exact GPU top-candidate extractor for fast non-greedy sampling (2 KB D2H vs 800 KB/row).
// Output layout (516 u32 words):
//   [0] count of tokens with softcapped(x) >= gmax - 12*temp (up to 256 stored)
//   [1] gmax bits (softcapped max)
//   [2] Z bits (full-vocab sum of exp((softcapped(x) - gmax) / temp))
//   [3] bad flag (non-zero if any NaN logit encountered)
//   [4 + 2*s], [4 + 2*s + 1] = raw logit bits, token id
extern "C" __global__ __launch_bounds__(256) void k_sample_cands_stage1(
    const float *logits, float *blk_max, uint *out, uint n_vocab, float softcap
) {
    const uint b = blockIdx.x;
    const uint tid = threadIdx.x, sg = tid >> 5, lane = tid & 31;
    if (b == 0 && tid == 0) {
        out[0] = 0;
        out[2] = 0;
        out[3] = 0;
    }
    const uint chunk = (n_vocab + 127u) >> 7;
    const uint v0 = b * chunk;
    const uint v1 = min(n_vocab, v0 + chunk);
    float mx = -INFINITY;
    uint bad = 0;
    for (uint v = v0 + tid; v < v1; v += 256u) {
        const float raw = logits[v];
        bad |= uint(isnan(raw));
        const float x = softcap > 0.0f ? softcap * tanhf(raw / softcap) : raw;
        mx = fmaxf(mx, x);
    }
    if (bad) atomicOr(&out[3], 1u);
    mx = simd_max(mx);
    __shared__ float s_w[8];
    if (lane == 0) s_w[sg] = mx;
    __syncthreads();
    if (sg == 0) {
        float v = lane < 8 ? s_w[lane] : -INFINITY;
        v = simd_max(v);
        if (lane == 0) blk_max[b] = v;
    }
}

extern "C" __global__ __launch_bounds__(256) void k_sample_cands_stage2(
    const float *logits, const float *blk_max, uint *out, uint n_vocab, float softcap, float temp
) {
    const uint b = blockIdx.x;
    const uint tid = threadIdx.x, sg = tid >> 5, lane = tid & 31;
    __shared__ float s_max, s_w[8];
    if (sg == 0) {
        float mx = fmaxf(fmaxf(blk_max[lane], blk_max[lane + 32]),
                         fmaxf(blk_max[lane + 64], blk_max[lane + 96]));
        mx = simd_max(mx);
        if (lane == 0) s_max = mx;
    }
    __syncthreads();
    const float gmax = s_max;
    const float t = fmaxf(temp, 1e-6f);
    const float inv_t = 1.0f / t;
    const float cut = gmax - 12.0f * t;
    if (b == 0 && tid == 0) out[1] = as_type<uint>(gmax);

    const uint chunk = (n_vocab + 127u) >> 7;
    const uint v0 = b * chunk;
    const uint v1 = min(n_vocab, v0 + chunk);
    float z_acc = 0.0f;
    for (uint v = v0 + tid; v < v1; v += 256u) {
        const float raw = logits[v];
        const float x = softcap > 0.0f ? softcap * tanhf(raw / softcap) : raw;
        const float scaled = (x - gmax) * inv_t;
        if (scaled > -40.0f) z_acc += expf(scaled);
        if (x >= cut) {
            const uint slot = atomicAdd(&out[0], 1u);
            if (slot < 256u) {
                out[4u + 2u * slot] = as_type<uint>(raw);
                out[4u + 2u * slot + 1u] = v;
            }
        }
    }
    z_acc = simd_sum(z_acc);
    if (lane == 0) s_w[sg] = z_acc;
    __syncthreads();
    if (sg == 0) {
        float v = lane < 8 ? s_w[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0 && v > 0.0f) atomicAdd(reinterpret_cast<float *>(&out[2]), v);
    }
}
