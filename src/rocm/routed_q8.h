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
    // No carry between bytes: every IQ3_XXS magnitude is positive.
    return (word ^ mask) + add;
}

#ifdef __HIPCC__
__device__ __forceinline__ I32x2 q8_words(const Q8Group &x, uint32_t octet) {
    return {int32_t(x.q[octet * 2]), int32_t(x.q[octet * 2 + 1])};
}

__device__ __forceinline__ I32x8 integer_wmma(I32x2 a, I32x2 b, I32x8 acc) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, acc, false);
}
#endif
} // namespace ink_routed_gu
