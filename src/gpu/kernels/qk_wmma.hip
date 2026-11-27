#include "dense_dequant.h"

namespace {
using F16x8 = _Float16 __attribute__((ext_vector_type(8)));
using F32x8 = float __attribute__((ext_vector_type(8)));
using U8x8 = uchar __attribute__((ext_vector_type(8)));

__device__ __forceinline__ U8x8 bytes(const uchar *p) {
    U8x8 result;
    __builtin_memcpy(&result, p, sizeof(result));
    return result;
}

// Within a K block all eight lanes' values belong to the same scale group.
template<uint K16>
__device__ __forceinline__ F16x8 fragment(const ink_quant::block_q5_K &b, uint frag, float d, float dm) {
    constexpr uint j = K16 / 2;
    const auto sm = ink_quant::q5k_scale_min(b, j, d, dm);
    const uint l = K16 % 2 * 16 + frag;
    const U8x8 lo = bytes(b.qs + j / 2 * 32 + l), hi = bytes(b.qh + l);
    const U8x8 q = ((lo >> (j % 2 * 4)) & 15) | (((hi >> j) & 1) << 4);
    const F32x8 fq = __builtin_convertvector(q, F32x8);
    return __builtin_convertvector(fq * sm.scale - sm.min, F16x8);
}

template<uint K16>
__device__ __forceinline__ F16x8 fragment(const ink_quant::block_q6_K &b, uint frag, float d, float) {
    constexpr uint n = K16 / 8, g = K16 / 2 % 4, l0 = K16 % 2 * 16;
    const uint l = l0 + frag;
    const U8x8 lo = bytes(b.ql + 64 * n + (g & 1) * 32 + l), hi = bytes(b.qh + 32 * n + l);
    const U8x8 q = ((lo >> (g / 2 * 4)) & 15) | (((hi >> (g * 2)) & 3) << 4);
    const F32x8 fq = __builtin_convertvector(q, F32x8) - 32.0f;
    const float scale = d * float(b.scales[8 * n + 2 * g + l0 / 16]);
    return __builtin_convertvector(fq * scale, F16x8);
}

__device__ __forceinline__ F16x8 activation(const float *x) {
    const auto *p = reinterpret_cast<const float4 *>(x);
    const float4 lo = p[0], hi = p[1];
    return __builtin_convertvector((F32x8){lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w}, F16x8);
}

template<uint K16, bool TwoTiles, class Block>
__device__ __forceinline__ void accumulate(const Block &b, uint frag, float d, float dm,
                                           const float *x, const float *x2, F32x8 &c, F32x8 &c2) {
    const F16x8 w = fragment<K16>(b, frag, d, dm);
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w, activation(x + K16 * 16), c);
    if constexpr (TwoTiles) c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w, activation(x2 + K16 * 16), c2);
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
        if constexpr (__is_same(Block, ink_quant::block_q5_K)) dm = __half2float(w->dmin);
        accumulate<0, TwoTiles>(*w, frag, d, dm, x + k, x2 + k, c, c2);
    }
    float *y = A + (token + col) * stride + s.out_off + row0 + frag;
    __builtin_memcpy(y, &c, sizeof(c));
    if constexpr (TwoTiles) __builtin_memcpy(y + 16 * stride, &c2, sizeof(c2));
}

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
    if (s.wtype == 13) project<ink_quant::block_q5_K>(s, args.tstride, row0, token, lane, batch.tokens, base, A);
    else project<ink_quant::block_q6_K>(s, args.tstride, row0, token, lane, batch.tokens, base, A);
}
