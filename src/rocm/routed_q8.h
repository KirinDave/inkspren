#pragma once
#include "routed_gu_layout.h"

namespace ink_routed_gu {
constexpr uint32_t q8_group_width = 32;
using I32x2 = int32_t __attribute__((ext_vector_type(2)));
using I32x8 = int32_t __attribute__((ext_vector_type(8)));

struct Q8Group {
    uint32_t q[8];
    float d;
};
static_assert(sizeof(Q8Group) == 36);

#ifdef __HIPCC__
__host__ __device__ __forceinline__
#else
inline
#endif
uint32_t signed_codebook_word(uint32_t word, uint32_t signs) {
    uint32_t mask = 0, add = 0;
    #pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t bit = (signs >> i) & 1;
        mask |= (255u * bit) << (8 * i);
        add |= bit << (8 * i);
    }
    // Positive magnitude bytes ensure that adding a sign bit cannot carry.
    return (word ^ mask) + add;
}

#ifdef __HIPCC__
__device__ __forceinline__ I32x2 q8_words(const Q8Group &x, uint32_t octet) {
    return {int32_t(x.q[octet * 2]), int32_t(x.q[octet * 2 + 1])};
}

__device__ __forceinline__ I32x8 integer_wmma(I32x2 a, I32x2 b, I32x8 acc) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, acc, false);
}
__device__ __forceinline__ uint32_t quantize_q8_part(const float *group_start, Q8Group &out, uint32_t part) {
    constexpr uint32_t threads_per_group = 8;
    float values[4];
    __builtin_memcpy(values, group_start + part * 4, sizeof(values));
    float max_abs = 0.0f;
    uint32_t invalid = 0;
    #pragma unroll
    for (float x : values) {
        max_abs = fmaxf(max_abs, fabsf(x));
        invalid |= !isfinite(x);
    }
    #pragma unroll
    for (uint32_t offset = threads_per_group / 2; offset != 0; offset /= 2) {
        max_abs = fmaxf(max_abs, __shfl_xor(max_abs, offset, threads_per_group));
        invalid |= __shfl_xor(invalid, offset, threads_per_group);
    }
    const float inv = max_abs > 0.0f ? 127.0f / max_abs : 0.0f;
    uint32_t packed = 0;
    float d = 0.0f;
    if (invalid) {
        d = __int_as_float(0x7fc00000);
    } else if (max_abs > 0.0f) {
        const bool normal_inv = isfinite(inv);
        d = normal_inv ? 1.0f / inv : max_abs / 127.0f;
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            const float scaled = normal_inv ? values[i] * inv : (values[i] / max_abs) * 127.0f;
            const int q = min(127, max(-127, int(roundf(scaled))));
            packed |= uint32_t(uint8_t(q)) << (8 * i);
        }
    }
    out.q[part] = packed;
    if (part == 0) out.d = d;
    return packed;
}
#endif
} // namespace ink_routed_gu
