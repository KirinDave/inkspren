#pragma once
#include "routed_gu_layout.h"
#include "routed_codebooks.h"
#include "routed_q8.h"

#if defined(__HIPCC__) || defined(__CUDACC__)
#define INK_IQ2_Q8 __device__ __forceinline__
#else
#include <array>
#define INK_IQ2_Q8 inline
#endif

namespace ink_routed_gu {

#ifndef INK_GPU_CC
using I32x2 = std::array<int32_t, 2>;
#endif

template <Format F>
constexpr uint32_t iq2_q8_scale_cols = (F == Format::iq2_xxs || F == Format::iq1_s) ? 32 : 16;

template <Format F, class Ptr>
INK_IQ2_Q8 I32x2 decode_iq2_octet(Ptr block, uint32_t octet) {
    static_assert(F == Format::iq2_xxs || F == Format::iq2_xs || F == Format::iq2_s);
    const auto code = unpack<F>(block, octet);
    const uint64_t grid = [&] {
        if constexpr (F == Format::iq2_xxs) return grid_iq2_xxs[code.grid];
        else if constexpr (F == Format::iq2_xs) return grid_iq2_xs[code.grid];
        else return grid_iq2_s[code.grid];
    }();
    return {int32_t(signed_codebook_word(uint32_t(grid), code.signs & 15)),
            int32_t(signed_codebook_word(uint32_t(grid >> 32), code.signs >> 4))};
}

} // namespace ink_routed_gu

#undef INK_IQ2_Q8
