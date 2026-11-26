#include "routed_gu_layout.h"
#include <array>
#include <cassert>
#include <cstdio>

using namespace ink_routed_gu;

int main() {
    constexpr uint32_t grid[] = {
#include "iq3-xxs-grid.inc"
    };
    static_assert(sizeof(grid) / sizeof(grid[0]) == 256);
    static_assert(row_bytes == 882 && expert_bytes == 2032128);
    std::array<uint8_t, iq3_xxs_bytes> block{};
    block[0] = 0x00;
    block[1] = 0xbc;
    assert(le16(block.data()) == 0xbc00);  // negative FP16 block scale
    for (uint32_t i = 0; i < 64; ++i) block[2 + i] = uint8_t(i + 192);
    for (uint32_t g = 0; g < 8; ++g) {
        // Cover all four sign-field shifts, boundary bytes and the final metadata word.
        const auto meta = ((8 + g) << 28) | (127 << 21) | (64 << 14) | (1 << 7);
        for (uint32_t i = 0; i < 4; ++i) block[66 + g * 4 + i] = uint8_t(meta >> (8 * i));
    }
    constexpr uint32_t signs[]{0, 129, 192, 255};
    for (uint32_t i = 0; i < 32; ++i) {
        const auto code = iq3_xxs_octet(block.data(), i);
        assert(code.low_grid == 192 + 2 * i && code.high_grid == 193 + 2 * i);
        assert(code.signs == signs[i % 4] && code.twice_scale == 17 + 2 * (i / 4));
    }
    const uint32_t packed = 0x3e240c04;
    assert(level(packed, 0x81, 0) == -4);
    assert(level(packed, 0x81, 1) == 12);
    assert(level(packed, 0x81, 2) == 36);
    assert(level(packed, 0x81, 3) == 62);
    assert(level(packed, 0x81, 7) == -62);
    assert(grid[0] == 0x04040404 && grid[2] == 0x04040424);
    for (uint32_t i = 0; i < 128; ++i) {
        const auto mask = signed_octet_mask(i);
        assert((mask & 127) == i && __builtin_popcount(mask) % 2 == 0);
    }
    assert(iq3_xxs_scale(-1.0f, 1) == -0.25f);
    assert(iq3_xxs_scale(-1.0f, 31) == -7.75f);
    assert(iq3_xxs_scale(2.0f, 17) == 8.50f);
    const auto last = row_offset(experts - 1, width - 1);
    assert(last + row_bytes == experts * expert_bytes);
    assert(row_offset(11, width - 1) + row_bytes == row_offset(12, 0));
    assert(row_offset(3, 1152) - row_offset(3, 0) == 1152 * row_bytes);
    std::array<uint8_t, row_bytes> tail{};
    const auto* final_block = tail.data() + row_bytes - iq3_xxs_bytes;
    const auto decoded = iq3_xxs_octet(final_block, 31);
    assert(decoded.low_grid == 0 && decoded.high_grid == 0 && decoded.signs == 0 && decoded.twice_scale == 1);
    std::puts("IQ3_XXS block, signed codebook, expert stride and last-row tests passed");
}
