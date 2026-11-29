#include "dense_dequant.h"
#include "cuda_dense_fp16.h"

namespace {
#if defined(__CUDACC__) && !defined(INK_CUDA_DENSE_GFX12_LAYOUT)
using namespace ink_cuda_dense;

__device__ __forceinline__ uint32_t dequant_pair(const ink_quant::block_q4_K &b, uint k16, uint frag, float d, float dm) {
    const uint j = k16 / 2;
    const auto sm = ink_quant::q4k_scale_min(b, j, d, dm);
    const uint l = k16 % 2 * 16 + frag;
    const auto get = [&](uint i) {
        const uint q = (b.qs[j / 2 * 32 + i] >> (j % 2 * 4)) & 15;
        return float(q) * sm.scale - sm.min;
    };
    return pair(get(l), get(l + 1));
}

__device__ __forceinline__ uint32_t dequant_pair(const ink_quant::block_q5_K &b, uint k16, uint frag, float d, float dm) {
    const uint j = k16 / 2;
    const auto sm = ink_quant::q5k_scale_min(b, j, d, dm);
    const uint l = k16 % 2 * 16 + frag;
    const auto get = [&](uint i) {
        const uint lo = b.qs[j / 2 * 32 + i], hi = b.qh[i];
        const uint q = ((lo >> (j % 2 * 4)) & 15) | (((hi >> j) & 1) << 4);
        return float(q) * sm.scale - sm.min;
    };
    return pair(get(l), get(l + 1));
}

__device__ __forceinline__ uint32_t dequant_pair(const ink_quant::block_q6_K &b, uint k16, uint frag, float d, float) {
    const uint n = k16 / 8, g = k16 / 2 % 4, l0 = k16 % 2 * 16;
    const float scale = d * float(b.scales[8 * n + 2 * g + l0 / 16]);
    const auto get = [&](uint i) {
        const uint lo = b.ql[64 * n + (g & 1) * 32 + i], hi = b.qh[32 * n + i];
        const uint q = ((lo >> (g / 2 * 4)) & 15) | (((hi >> (g * 2)) & 3) << 4);
        return (float(q) - 32.0f) * scale;
    };
    return pair(get(l0 + frag), get(l0 + frag + 1));
}

template<class Block>
__device__ __forceinline__ uint32_t dequant_pair(const Block &b, uint k16, uint frag, float d, float) {
    float w[2];
    ink_quant::lowbit_weights(b, k16 * 16 + frag, d, w);
    return pair(w[0], w[1]);
}

template<bool TwoTiles, class Block>
__device__ __forceinline__ void project(const Seg &s, uint stride, uint row0, uint token,
                                       uint lane_id, const uchar *base, float *A) {
    const Lane lane(lane_id);
    const auto *w0 = reinterpret_cast<const Block *>(base + (row0 + lane.group) * s.row_bytes);
    const auto *w1 = reinterpret_cast<const Block *>(base + (row0 + lane.group + 8) * s.row_bytes);
    const float *x = A + (token + lane.group) * stride + s.in_off + lane.pair_k;
    Tile c, c2;
    for (uint k = 0; k < s.K; k += 256, ++w0, ++w1) {
        const float d0 = __half2float(w0->d), d1 = __half2float(w1->d);
        float dm0 = 0, dm1 = 0;
        if constexpr (std::is_same_v<Block, ink_quant::block_q5_K> || std::is_same_v<Block, ink_quant::block_q4_K>) {
            dm0 = __half2float(w0->dmin);
            dm1 = __half2float(w1->dmin);
        }
        // Keep each K16 dependent on the previous one without unrolling an
        // entire 256-column block into overlapping weight/activation lifetimes.
#pragma unroll 1
        for (uint i = 0; i < 16; ++i) {
            const uint f = lane.pair_k;
            const Weights w{dequant_pair(*w0, i, f, d0, dm0), dequant_pair(*w1, i, f, d1, dm1),
                            dequant_pair(*w0, i, f + 8, d0, dm0), dequant_pair(*w1, i, f + 8, d1, dm1)};
            const float *lo = x + k + i * 16, *hi = lo + 8 * stride;
            c.add(w, lo, hi);
            if constexpr (TwoTiles) c2.add(w, lo + 16 * stride, hi + 16 * stride);
        }
    }
    float *y = A + token * stride + s.out_off + row0;
    c.store(y, stride, lane);
    if constexpr (TwoTiles) c2.store(y + 16 * stride, stride, lane);
}
#else
__device__ __forceinline__ U8x8 bytes(const uchar *p) {
    U8x8 result;
    ink_memcpy(&result, p, sizeof(result));
    return result;
}

template<uint K16>
__device__ __forceinline__ F16x8 fragment(const ink_quant::block_q4_K &b, uint frag, float d, float dm) {
    constexpr uint j = K16 / 2;
    const auto sm = ink_quant::q4k_scale_min(b, j, d, dm);
    const uint l = K16 % 2 * 16 + frag;
    const U8x8 q = (bytes(b.qs + j / 2 * 32 + l) >> (j % 2 * 4)) & 15;
    const F32x8 fq = ink_u8x8_to_f32x8(q);
    return ink_f32x8_to_f16x8(fq * sm.scale - sm.min);
}

// Within a K block all eight lanes' values belong to the same scale group.
template<uint K16>
__device__ __forceinline__ F16x8 fragment(const ink_quant::block_q5_K &b, uint frag, float d, float dm) {
    constexpr uint j = K16 / 2;
    const auto sm = ink_quant::q5k_scale_min(b, j, d, dm);
    const uint l = K16 % 2 * 16 + frag;
    const U8x8 lo = bytes(b.qs + j / 2 * 32 + l), hi = bytes(b.qh + l);
    const U8x8 q = ((lo >> (j % 2 * 4)) & 15) | (((hi >> j) & 1) << 4);
    const F32x8 fq = ink_u8x8_to_f32x8(q);
    return ink_f32x8_to_f16x8(fq * sm.scale - sm.min);
}

template<uint K16>
__device__ __forceinline__ F16x8 fragment(const ink_quant::block_q6_K &b, uint frag, float d, float) {
    constexpr uint n = K16 / 8, g = K16 / 2 % 4, l0 = K16 % 2 * 16;
    const uint l = l0 + frag;
    const U8x8 lo = bytes(b.ql + 64 * n + (g & 1) * 32 + l), hi = bytes(b.qh + 32 * n + l);
    const U8x8 q = ((lo >> (g / 2 * 4)) & 15) | (((hi >> (g * 2)) & 3) << 4);
    const F32x8 fq = ink_u8x8_to_f32x8(q) - 32.0f;
    const float scale = d * float(b.scales[8 * n + 2 * g + l0 / 16]);
    return ink_f32x8_to_f16x8(fq * scale);
}

template<uint K16, class Block>
__device__ __forceinline__ F16x8 fragment(const Block &b, uint frag, float d, float) {
    float w[8];
    ink_quant::lowbit_weights(b, K16 * 16 + frag, d, w);
    F32x8 v;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) v[i] = w[i];
    return ink_f32x8_to_f16x8(v);
}

__device__ __forceinline__ F16x8 activation(const float *x) {
    const auto *p = reinterpret_cast<const float4 *>(x);
    const float4 lo = p[0], hi = p[1];
    F32x8 v;
    v[0] = lo.x; v[1] = lo.y; v[2] = lo.z; v[3] = lo.w;
    v[4] = hi.x; v[5] = hi.y; v[6] = hi.z; v[7] = hi.w;
    return ink_f32x8_to_f16x8(v);
}

template<uint K16, bool TwoTiles, class Block>
__device__ __forceinline__ void accumulate(const Block &b, uint frag, float d, float dm,
                                           const float *x, const float *x2, F32x8 &c, F32x8 &c2) {
    const F16x8 w = fragment<K16>(b, frag, d, dm);
    c = ink_wmma_f32_16x16x16_f16(w, activation(x + K16 * 16), c);
    if constexpr (TwoTiles) c2 = ink_wmma_f32_16x16x16_f16(w, activation(x2 + K16 * 16), c2);
    if constexpr (K16 < 15) accumulate<K16 + 1, TwoTiles>(b, frag, d, dm, x, x2, c, c2);
}

// Matches Q8 WMMA's lane-to-token/row mapping and raw FP32 store contract.
template<bool TwoTiles, class Block>
__device__ __forceinline__ void project(const Seg &s, uint stride, uint row0, uint token,
                                       uint lane, const uchar *base, float *A) {
    const uint col = lane % 16, frag = lane / 16 * 8;
    const auto *w = reinterpret_cast<const Block *>(base + (row0 + col) * s.row_bytes);
    const float *x = A + (token + col) * stride + s.in_off + frag;
    const float *x2 = x + (TwoTiles ? 16 * stride : 0);
    F32x8 c{}, c2{};
    for (uint k = 0; k < s.K; k += 256, ++w) {
        const float d = __half2float(w->d);
        float dm = 0;
        if constexpr (std::is_same_v<Block, ink_quant::block_q5_K> || std::is_same_v<Block, ink_quant::block_q4_K>) dm = __half2float(w->dmin);
        accumulate<0, TwoTiles>(*w, frag, d, dm, x + k, x2 + k, c, c2);
    }
    float *y = A + (token + col) * stride + s.out_off + row0 + frag;
    ink_memcpy(y, &c, sizeof(c));
    if constexpr (TwoTiles) ink_memcpy(y + 16 * stride, &c2, sizeof(c2));
}

#endif

template<class Block>
__device__ __forceinline__ void project(const Seg &s, uint stride, uint row0, uint token,
                                       uint lane, uint tokens, const uchar *base, float *A) {
    if (token + 32 <= tokens) project<true, Block>(s, stride, row0, token, lane, base, A);
    else project<false, Block>(s, stride, row0, token, lane, base, A);
}
} // namespace

INK_KERNEL(k_mv_qk_wmma) {
    (void)KV; (void)CS; (void)toks;
    const auto &batch = arg<MvQ8Args>(packed_args);
    const auto &args = batch.mv;
    uint si = 0;
    while (si + 1 < args.nseg && blockIdx.x >= args.seg[si + 1].tg_start) ++si;
    const Seg &s = args.seg[si];
    const uint row0 = (blockIdx.x - s.tg_start) * 64 + threadIdx.x / 32 * 16;
    const uchar *base = (s.weight_src == 1 ? PB : W) + ((ulong(s.w_hi) << 32) | s.w_lo);
    const uint token = blockIdx.y * 32, lane = threadIdx.x % 32;
    if (s.wtype == 12) project<ink_quant::block_q4_K>(s, args.tstride, row0, token, lane, batch.tokens, base, A);
    else if (s.wtype == 13) project<ink_quant::block_q5_K>(s, args.tstride, row0, token, lane, batch.tokens, base, A);
    else if (s.wtype == 18) project<ink_quant::block_iq3_xxs>(s, args.tstride, row0, token, lane, batch.tokens, base, A);
    else if (s.wtype == 23) project<ink_quant::block_iq4_xs>(s, args.tstride, row0, token, lane, batch.tokens, base, A);
    else project<ink_quant::block_q6_K>(s, args.tstride, row0, token, lane, batch.tokens, base, A);
}
