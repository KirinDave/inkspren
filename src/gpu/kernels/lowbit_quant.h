#pragma once

#include "routed_gu_layout.h"
#include "routed_codebooks.h"

#if defined(__HIPCC__) || defined(__CUDACC__)
#define INK_LOWBIT __device__ __forceinline__
#else
#define INK_LOWBIT inline
#endif

namespace ink_quant {
using ink_routed_gu::le16;

constexpr uint32_t iq4_xs_bytes = 136;

struct Iq1Octet {
    uint16_t grid;
    int delta8;
    float scale;
};

INK_LOWBIT Iq1Octet iq1_s_octet(const uint8_t *b, uint32_t octet, float d) {
    const uint32_t meta = le16(b + 34 + 2 * (octet / 4));
    const uint32_t code = b[2 + octet] | (((meta >> (3 * (octet % 4))) & 7) << 8);
    return {ink_routed_gu::grid_iq1_s[code], (meta & 0x8000) ? -1 : 1,
            d * float(1 + 2 * ((meta >> 12) & 7)) * 0.125f};
}

INK_LOWBIT int iq1_s_level(Iq1Octet q, uint32_t i) {
    return (int((q.grid >> (2 * i)) & 3) - 1) * 8 + q.delta8;
}

INK_LOWBIT int q2_0_level(const uint8_t *b, uint32_t i) {
    return int((b[2 + i / 4] >> (2 * (i % 4))) & 3) - 1;
}

INK_LOWBIT float iq4_xs_scale(const uint8_t *b, uint32_t group, float d) {
    const uint32_t lo = (b[4 + group / 2] >> (4 * (group % 2))) & 15;
    const uint32_t hi = (le16(b + 2) >> (2 * group)) & 3;
    return d * float(int(lo | (hi << 4)) - 32);
}

INK_LOWBIT int iq4_xs_level(const uint8_t *b, uint32_t i) {
    const uint32_t q = b[8 + i / 32 * 16 + i % 16];
    return ink_routed_gu::levels_iq4_nl[(q >> (4 * (i / 16 % 2))) & 15];
}

struct Iq3Octet {
    uint32_t low, high, signs;
    float scale;
};

INK_LOWBIT Iq3Octet iq3_xxs_octet(const uint8_t *b, uint32_t octet, float d) {
    using namespace ink_routed_gu;
    const auto q = unpack<Format::iq3_xxs>(b, octet);
    return {grid_iq3_xxs[q.grid & 255], grid_iq3_xxs[q.grid >> 8], q.signs,
            scale<Format::iq3_xxs>(d, q.twice_scale)};
}

INK_LOWBIT int iq3_xxs_level(Iq3Octet q, uint32_t i) {
    return ink_routed_gu::level(i < 4 ? q.low : q.high, q.signs, i);
}

} // namespace ink_quant
#undef INK_LOWBIT
