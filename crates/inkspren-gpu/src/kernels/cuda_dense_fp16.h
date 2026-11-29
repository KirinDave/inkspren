#pragma once

#include "gpu_compat.h"

#if defined(__CUDACC__) && !defined(INK_CUDA_DENSE_GFX12_LAYOUT)
namespace ink_cuda_dense {

__device__ __forceinline__ uint32_t pair(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    uint32_t bits;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

__device__ __forceinline__ uint32_t load_pair(const float *x) {
    const float2 v = *reinterpret_cast<const float2 *>(x);
    return pair(v.x, v.y);
}

// PTX m16n8k16: group g owns rows g and g+8 of A, and B column g.
// Thread t owns K pairs (2t, 2t+1) and (2t+8, 2t+9).
struct Lane {
    uint group, pair_k;

    __device__ explicit Lane(uint lane) : group(lane / 4), pair_k(2 * (lane % 4)) {}
};

struct Weights {
    uint32_t a0, a1, a2, a3;
};

struct Tile {
    float c[2][4]{};

    __device__ __forceinline__ void add(Weights a, const float *lo, const float *hi) {
        uint32_t b0 = load_pair(lo), b1 = load_pair(lo + 8);
        ink_cuda_mma::mma_f16_m16n8k16(a.a0, a.a1, a.a2, a.a3, b0, b1, c[0][0], c[0][1], c[0][2], c[0][3]);
        b0 = load_pair(hi);
        b1 = load_pair(hi + 8);
        ink_cuda_mma::mma_f16_m16n8k16(a.a0, a.a1, a.a2, a.a3, b0, b1, c[1][0], c[1][1], c[1][2], c[1][3]);
    }

    __device__ __forceinline__ void store(float *y, uint stride, Lane lane) const {
        // C's N pair is 2t,2t+1, not the input B column g. Each C lane
        // stores both output rows at those token positions and at N+8.
#pragma unroll
        for (uint n = 0; n < 2; ++n) {
            float *out = y + (lane.pair_k + n * 8) * stride + lane.group;
            out[0] = c[n][0];
            out[stride] = c[n][1];
            out[8] = c[n][2];
            out[stride + 8] = c[n][3];
        }
    }
};

} // namespace ink_cuda_dense
#endif
