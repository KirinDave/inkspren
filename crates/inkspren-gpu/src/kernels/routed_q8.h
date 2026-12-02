#pragma once
#include "gpu_compat.h"
#include "routed_gu_layout.h"

namespace ink_routed_gu {
constexpr uint32_t q8_group_width = 32;

struct Q8Group {
    uint32_t q[8];
    float d;
};
static_assert(sizeof(Q8Group) == 36);

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__ __forceinline__
#else
inline
#endif
uint32_t signed_codebook_word(uint32_t word, uint32_t signs) {
    // Expand the 4 low sign bits into byte lanes 0, 8, 16, 24 with zero inter-byte carry,
    // then negate flagged positive magnitude bytes in two's complement without carry.
    const uint32_t add = ((signs & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint32_t mask = add * 0xFFu;
    return (word ^ mask) + add;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
__device__ __forceinline__ I32x2 q8_words(const Q8Group &x, uint32_t octet) {
    return {int32_t(x.q[octet * 2]), int32_t(x.q[octet * 2 + 1])};
}

__device__ __forceinline__ WmmaS8Frag q8_wmma_words(const Q8Group &x, uint32_t half_group, uint32_t plane) {
    return ink_wmma_s8_from_planes(
        [&](uint32_t p) { return q8_words(x, half_group * 2u + p); },
        plane);
}

__device__ __forceinline__ uint32_t quantize_q8_part(const float *group_start, Q8Group &out, uint32_t part) {
    constexpr uint32_t threads_per_group = 8;
    float values[4];
    ink_memcpy(values, group_start + part * 4, sizeof(values));
    float max_abs = 0.0f;
    uint32_t invalid = 0;
    #pragma unroll
    for (float x : values) {
        max_abs = fmaxf(max_abs, fabsf(x));
        invalid |= !isfinite(x);
    }
    #pragma unroll
    for (uint32_t offset = threads_per_group / 2; offset != 0; offset /= 2) {
        max_abs = fmaxf(max_abs, ink_subwarp_xor<8>(max_abs, int(offset)));
        invalid |= ink_subwarp_xor<8>(invalid, int(offset));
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
