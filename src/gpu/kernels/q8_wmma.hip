#include "decode_common.h"
#include "cuda_dense_fp16.h"

namespace {
#if defined(__CUDACC__) && !defined(INK_CUDA_DENSE_GFX12_LAYOUT)
using namespace ink_cuda_dense;

__device__ __forceinline__ uint32_t dequant_pair(const ink_quant::block_q8_0 &w, uint k, float d) {
    return pair(float(w.qs[k]) * d, float(w.qs[k + 1]) * d);
}

template<bool TwoTiles>
__device__ __forceinline__ void project(
    const Seg &s, const uint stride, const uint row0, const uint token, const uint lane_id,
    const uchar *base, float *A
) {
    const Lane lane(lane_id);
    using Block = ink_quant::block_q8_0;
    const auto *w0 = reinterpret_cast<const Block *>(base + (row0 + lane.group) * s.row_bytes);
    const auto *w1 = reinterpret_cast<const Block *>(base + (row0 + lane.group + 8) * s.row_bytes);
    const float *x = A + (token + lane.group) * stride + s.in_off + lane.pair_k;
    Tile c, c2;
    for (uint k = 0; k < s.K; k += 32, ++w0, ++w1) {
        const float d0 = __half2float(w0->d), d1 = __half2float(w1->d);
#pragma unroll
        for (uint j = 0; j < 32; j += 16) {
            const uint i = j + lane.pair_k;
            const Weights w{dequant_pair(*w0, i, d0), dequant_pair(*w1, i, d1),
                            dequant_pair(*w0, i + 8, d0), dequant_pair(*w1, i + 8, d1)};
            const float *lo = x + k + j, *hi = lo + 8 * stride;
            c.add(w, lo, hi);
            if constexpr (TwoTiles) c2.add(w, lo + 16 * stride, hi + 16 * stride);
        }
    }
    float *y = A + token * stride + s.out_off + row0;
    c.store(y, stride, lane);
    if constexpr (TwoTiles) c2.store(y + 16 * stride, stride, lane);
}
#else
__device__ __forceinline__ F16x8 weights(const int8_t *q, ink_f16 scale) {
    I8x8 packed;
    ink_memcpy(&packed, q, sizeof(packed));
    return ink_i8x8_scaled_to_f16x8(packed, scale);
}

__device__ __forceinline__ F16x8 activation(const float *x) {
    const auto *p = reinterpret_cast<const float4 *>(x);
    const float4 lo = p[0], hi = p[1];
    F32x8 v;
    v[0] = lo.x; v[1] = lo.y; v[2] = lo.z; v[3] = lo.w;
    v[4] = hi.x; v[5] = hi.y; v[6] = hi.z; v[7] = hi.w;
    return ink_f32x8_to_f16x8(v);
}

template<bool TwoTiles>
__device__ __forceinline__ void project(
    const Seg &s, const uint stride, const uint row0, const uint token, const uint lane,
    const uchar *base, float *A
) {
    const uint col = lane % 16, frag = lane / 16 * 8;
    const auto *w = reinterpret_cast<const ink_quant::block_q8_0 *>(base + (row0 + col) * s.row_bytes);
    const float *x = A + (token + col) * stride + s.in_off + frag;
    const float *x2 = x + (TwoTiles ? 16 * stride : 0);
    F32x8 c{}, c2{};
    for (uint k = 0; k < s.K; k += 32, ++w) {
        const ink_f16 d = ink_to_f16(__half2float(w->d));
        const F16x8 w0 = weights(w->qs + frag, d);
        const F16x8 w1 = weights(w->qs + frag + 16, d);
        c = ink_wmma_f32_16x16x16_f16(w0, activation(x + k), c);
        c = ink_wmma_f32_16x16x16_f16(w1, activation(x + k + 16), c);
        if constexpr (TwoTiles) {
            c2 = ink_wmma_f32_16x16x16_f16(w0, activation(x2 + k), c2);
            c2 = ink_wmma_f32_16x16x16_f16(w1, activation(x2 + k + 16), c2);
        }
    }
    // Operand A is one packed weight row per lane pair; B is one physical
    // token. C holds eight contiguous output channels for that same token.
    float *y = A + (token + col) * stride + s.out_off + row0 + frag;
    ink_memcpy(y, &c, sizeof(c));
    if constexpr (TwoTiles) ink_memcpy(y + 16 * stride, &c2, sizeof(c2));
}
#endif
} // namespace

INK_KERNEL(k_mv_q8_wmma) {
    (void)KV; (void)CS; (void)toks;
    const auto &batch = arg<MvQ8Args>(packed_args);
    const auto &args = batch.mv;
    uint si = 0;
    while (si + 1 < args.nseg && blockIdx.x >= args.seg[si + 1].tg_start) ++si;
    const Seg &s = args.seg[si];
    const uint row0 = (blockIdx.x - s.tg_start) * 64 + threadIdx.x / 32 * 16;
    const uchar *base = (s.weight_src == 1 ? PB : W) + ((ulong(s.w_hi) << 32) | s.w_lo);
    const uint token = blockIdx.y * 32, lane = threadIdx.x % 32;
    if (token + 32 <= batch.tokens) project<true>(s, args.tstride, row0, token, lane, base, A);
    else project<false>(s, args.tstride, row0, token, lane, base, A);
}
