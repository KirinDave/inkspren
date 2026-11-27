#pragma once
#include "routed_gu_layout.h"

namespace ink_mmvq {
using namespace ink_routed_gu;

#if defined(__HIPCC__) || defined(__CUDACC__)
#define INK_B1 inline __host__ __device__
#else
#define INK_B1 inline
#endif

INK_B1 int q8_round(float scaled) {
    const auto rounded = int(roundf(scaled));
    return rounded < -127 ? -127 : rounded > 127 ? 127 : rounded;
}

INK_B1 uint32_t insert_byte(uint32_t word, int value, uint32_t byte) {
    return word | (uint32_t(uint8_t(value)) << (8 * byte));
}

INK_B1 int signed_byte(uint32_t word, uint32_t byte) {
    const auto q = int((word >> (8 * byte)) & 255);
    return q < 128 ? q : q - 256;
}

#undef INK_B1
} // namespace ink_mmvq
