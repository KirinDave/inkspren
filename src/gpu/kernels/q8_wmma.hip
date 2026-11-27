#include "decode_common.h"

namespace {
using F16x8 = _Float16 __attribute__((ext_vector_type(8)));
using F32x8 = float __attribute__((ext_vector_type(8)));
using I8x8 = int8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ F16x8 weights(const int8_t *q, _Float16 scale) {
    I8x8 packed;
    __builtin_memcpy(&packed, q, sizeof(packed));
    return __builtin_convertvector(packed, F16x8) * scale;
}

__device__ __forceinline__ F16x8 activation(const float *x) {
    const auto *p = reinterpret_cast<const float4 *>(x);
    const float4 lo = p[0], hi = p[1];
    return __builtin_convertvector((F32x8){lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w}, F16x8);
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
        const _Float16 d = static_cast<_Float16>(__half2float(w->d));
        const F16x8 w0 = weights(w->qs + frag, d);
        const F16x8 w1 = weights(w->qs + frag + 16, d);
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w0, activation(x + k), c);
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1, activation(x + k + 16), c);
        if constexpr (TwoTiles) {
            c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w0, activation(x2 + k), c2);
            c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(w1, activation(x2 + k + 16), c2);
        }
    }
    // Operand A is one packed weight row per lane pair; B is one physical
    // token. C holds eight contiguous output channels for that same token.
    float *y = A + (token + col) * stride + s.out_off + row0 + frag;
    __builtin_memcpy(y, &c, sizeof(c));
    if constexpr (TwoTiles) __builtin_memcpy(y + 16 * stride, &c2, sizeof(c2));
}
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
