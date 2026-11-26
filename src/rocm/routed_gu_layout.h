#pragma once
#include <stdint.h>

#ifdef __HIPCC__
#define INK_LAYOUT __host__ __device__ __forceinline__
#else
#define INK_LAYOUT inline
#endif

namespace ink_routed_gu {
constexpr uint32_t block_cols = 256;
constexpr uint32_t iq3_xxs_bytes = 98;
constexpr uint32_t width = 2304;
constexpr uint32_t experts = 128;
constexpr uint32_t slots = 8;
constexpr uint32_t row_bytes = width / block_cols * iq3_xxs_bytes;
constexpr uint32_t expert_bytes = width * row_bytes;

INK_LAYOUT uint32_t row_offset(uint32_t expert, uint32_t row) {
    return expert * expert_bytes + row * row_bytes;
}

INK_LAYOUT uint32_t le16(const uint8_t *p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8;
}

INK_LAYOUT uint32_t le32(const uint8_t *p) {
    return le16(p) | le16(p + 2) << 16;
}

INK_LAYOUT uint32_t signed_octet_mask(uint32_t bits) {
    // The format stores seven bits and makes the high bit their parity.
    const auto parity = uint32_t(__builtin_popcount(bits)) & 1u;
    return bits | parity << 7;
}

struct Octet {
    uint32_t low_grid;
    uint32_t high_grid;
    uint32_t signs;
    uint32_t twice_scale;
};

INK_LAYOUT Octet iq3_xxs_octet(const uint8_t *block, uint32_t octet) {
    const auto group = octet / 4;
    const auto meta = le32(block + 66 + 4 * group);
    return {block[2 + 2 * octet], block[3 + 2 * octet],
            signed_octet_mask((meta >> (7 * (octet % 4))) & 127), 1 + 2 * (meta >> 28)};
}

INK_LAYOUT float iq3_xxs_scale(float signed_block_scale, uint32_t twice_scale) {
    return signed_block_scale * (float(twice_scale) * 0.25f);
}

INK_LAYOUT int level(uint32_t grid, uint32_t signs, uint32_t lane) {
    const int magnitude = int((grid >> (8 * (lane % 4))) & 255);
    return (signs >> lane) & 1 ? -magnitude : magnitude;
}
}  // namespace ink_routed_gu
#undef INK_LAYOUT
