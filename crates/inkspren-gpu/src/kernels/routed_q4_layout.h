#pragma once
#include <stdint.h>

namespace ink_routed_q4 {
#if defined(__HIPCC__) || defined(__CUDACC__)
#define INK_Q4_INLINE __host__ __device__ __forceinline__
#else
#define INK_Q4_INLINE inline
#endif

struct ScaleMin { uint32_t scale, min; };

INK_Q4_INLINE ScaleMin scale_min(const uint8_t *scales, uint32_t group) {
    if (group < 4) return {scales[group] & 63u, scales[group + 4] & 63u};
    return {(scales[group + 4] & 15u) | ((scales[group - 4] >> 6) << 4),
            uint32_t(scales[group + 4] >> 4) | (uint32_t(scales[group] >> 6) << 4)};
}

INK_Q4_INLINE uint32_t nibble_word(const uint8_t *qs, uint32_t group, uint32_t word) {
    const uint8_t *p = qs + (group / 2) * 32 + 4 * word;
    uint32_t packed = uint32_t(p[0]) | (uint32_t(p[1]) << 8)
        | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    return (packed >> (4 * (group % 2))) & 0x0f0f0f0fu;
}
#undef INK_Q4_INLINE
} // namespace ink_routed_q4
