#pragma once
#include "routed_gu_layout.h"
#include "routed_codebooks.h"

#if defined(__HIPCC__) || defined(__CUDACC__)
#define INK_DOWN_LAYOUT __host__ __device__ __forceinline__
#else
#define INK_DOWN_LAYOUT inline
#endif

namespace ink_routed_gu {

INK_DOWN_LAYOUT uint32_t q2_signed_word(uint32_t packed) {
    uint32_t lanes = (packed | (packed << 12)) & 0x000f000f;
    lanes = (lanes | (lanes << 6)) & 0x03030303;
    // Bias each byte without borrowing from its neighbours.
    return ((lanes | 0x80808080) - 0x01010101) ^ 0x80808080;
}

template <Down F>
INK_DOWN_LAYOUT uint32_t down_q8_word(const uint8_t *block, uint32_t word) {
    uint32_t packed = 0;
    #pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t col = word * 4 + i;
        int level;
        if constexpr (F == Down::nvfp4) {
            level = nvfp4_level(nvfp4_code(block, col));
        } else if constexpr (F == Down::q2_0) {
            level = q2_0_level(block, col);
        } else {
            level = levels_iq4_nl[iq4_nl_code(block, col)];
        }
        packed |= uint32_t(uint8_t(level)) << (8 * i);
    }
    return packed;
}

} // namespace ink_routed_gu
#undef INK_DOWN_LAYOUT
