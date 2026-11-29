#pragma once
#include <stdint.h>

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(INK_CUDA_ROUTED_GFX12_LAYOUT)
#define INK_CUDA_ROUTED_S8 1
#define INK_S8_LAYOUT __host__ __device__
#else
#define INK_S8_LAYOUT
#endif

namespace ink_routed_s8 {

// PTX row-major A / column-major B, m16n8k16 s8. SM75 uses two
// m8n8k16 instructions with the same row halves and accumulator ownership.
struct Layout {
    uint32_t lane;

    INK_S8_LAYOUT constexpr uint32_t row(uint32_t half) const { return lane / 4 + 8 * half; }
    INK_S8_LAYOUT constexpr uint32_t k_word() const { return lane % 4; }
    INK_S8_LAYOUT constexpr uint32_t b_column(uint32_t half) const { return lane / 4 + 8 * half; }
    INK_S8_LAYOUT constexpr uint32_t c_row_half(uint32_t cell) const { return (cell % 4) / 2; }
    INK_S8_LAYOUT constexpr uint32_t c_row(uint32_t cell) const { return row(c_row_half(cell)); }
    INK_S8_LAYOUT constexpr uint32_t c_token_slot(uint32_t cell) const { return 2 * (cell / 4) + cell % 2; }
    INK_S8_LAYOUT constexpr uint32_t token(uint32_t slot) const {
        return 2 * (lane % 4) + slot % 2 + 8 * (slot / 2);
    }
    INK_S8_LAYOUT constexpr uint32_t c_column(uint32_t cell) const { return token(c_token_slot(cell)); }
};

// The paired planner emits only adjacent, full N16 descriptors of one expert.
template <uint32_t Tiles>
INK_S8_LAYOUT constexpr bool active_column(uint32_t count, uint32_t column) {
    static_assert(Tiles == 1 || Tiles == 2);
    return Tiles == 2 || column < count;
}

#if defined(INK_CUDA_ROUTED_S8)
__device__ __forceinline__ void accumulate(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1, I32x8 &c) {
    ink_cuda_mma::mma_s8_m16n8k16(a0, a1, b0, c[0], c[1], c[2], c[3]);
    ink_cuda_mma::mma_s8_m16n8k16(a0, a1, b1, c[4], c[5], c[6], c[7]);
}
#endif

} // namespace ink_routed_s8
#undef INK_S8_LAYOUT
