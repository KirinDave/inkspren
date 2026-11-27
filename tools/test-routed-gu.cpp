#include "routed_gu_layout.h"
#include "routed_codebooks.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <cmath>

using namespace ink_routed_gu;

template <Format F>
void check_iq2(uint32_t octet, uint32_t index, uint32_t signs, uint32_t scale, uint8_t high) {
    std::array<uint8_t, block_bytes<F>> packed{};
    const uint32_t group = octet / 4;
    const uint32_t within = octet % 4;
    if constexpr (F == Format::iq2_xxs) {
        packed[2 + group * 8 + within] = uint8_t(index);
        const uint32_t meta = (signs << (7 * within)) | (scale << 28);
        for (uint32_t j = 0; j < 4; ++j) packed[6 + group * 8 + j] = uint8_t(meta >> (8 * j));
    } else if constexpr (F == Format::iq2_xs) {
        const uint32_t code = index | signs << 9;
        packed[2 + 2 * octet] = uint8_t(code);
        packed[3 + 2 * octet] = uint8_t(code >> 8);
        packed[66 + group] = uint8_t(scale << ((within / 2) * 4));
    } else {
        packed[2 + octet] = uint8_t(index);
        packed[34 + octet] = uint8_t(signs);
        packed[66 + group] = uint8_t(high << (2 * within));
        packed[74 + group] = uint8_t(scale << ((within / 2) * 4));
    }
    const auto out = unpack<F>(packed.data(), octet);
    assert(out.grid == index);
    assert(out.signs == (F == Format::iq2_s ? signs : signed_octet_mask(signs)));
    assert(out.twice_scale == 1 + 2 * scale);
    assert(row_offset<F>(127, 2303) + row_bytes<F> == 128 * expert_bytes<F>);
}

void check_down() {
    static_assert(down_row_bytes<Down::iq4_nl> == 648 && down_row_bytes<Down::nvfp4> == 648);
    constexpr int magnitudes[]{0, 1, 2, 3, 4, 6, 8, 12};
    for (unsigned i = 0; i < 8; ++i) {
        assert(nvfp4_level(i) == magnitudes[i]);
        assert(nvfp4_level(i + 8) == -magnitudes[i]);
    }
    for (unsigned i = 0; i < 256; ++i) {
        const int exponent = ((i >> 3) & 15);
        const float mantissa = i & 7;
        const auto want = i == 0x7f ? 0.0f : exponent == 0 ? std::ldexp(mantissa, -10)
            : std::ldexp(1.0f + mantissa / 8.0f, exponent - 8);
        assert(nvfp4_scale(uint8_t(i)) == want);
    }
    constexpr std::array<uint8_t, 36> nv = [] {
        std::array<uint8_t, 36> b{};
        for (uint32_t group = 0; group < 4; ++group) {
            for (uint32_t i = 0; i < 8; ++i) b[4 + group*8 + i] = uint8_t(((3 - group) * 4 + i%4) << 4 | (group * 4 + i%4));
        }
        return b;
    }();
    for (uint32_t i = 0; i < 64; ++i) {
        const auto group = i / 16;
        const auto code = i % 16 < 8 ? group * 4 + i%4 : (3 - group) * 4 + i%4;
        assert(nvfp4_code(nv.data(), i) == code);
    }
    std::array<uint8_t, 18> iq{};
    for (uint32_t i = 0; i < 16; ++i) iq[2 + i] = uint8_t((15 - i) << 4 | i);
    for (uint32_t i = 0; i < 32; ++i) assert(iq4_nl_code(iq.data(), i) == (i < 16 ? i : 31 - i));
    assert(levels_iq4_nl[0] == -127 && levels_iq4_nl[15] == 113);
}

int main() {
    static_assert(row_bytes<Format::iq3_xxs> == 882 && expert_bytes<Format::iq3_xxs> == 2032128);
    std::array<uint8_t, block_bytes<Format::iq3_xxs>> block{};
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
        const auto code = unpack<Format::iq3_xxs>(block.data(), i);
        assert(code.grid == (192 + 2 * i) + ((193 + 2 * i) << 8));
        assert(code.signs == signs[i % 4] && code.twice_scale == 17 + 2 * (i / 4));
    }
    const uint32_t packed = 0x3e240c04;
    assert(level(packed, 0x81, 0) == -4);
    assert(level(packed, 0x81, 1) == 12);
    assert(level(packed, 0x81, 2) == 36);
    assert(level(packed, 0x81, 3) == 62);
    assert(level(packed, 0x81, 7) == -62);
    assert(grid_iq3_xxs[0] == 0x04040404 && grid_iq3_xxs[2] == 0x04040424);
    for (uint32_t i = 0; i < 128; ++i) {
        const auto mask = signed_octet_mask(i);
        assert((mask & 127) == i && __builtin_popcount(mask) % 2 == 0);
    }
    assert(scale<Format::iq3_xxs>(-1.0f, 1) == -0.25f);
    assert(scale<Format::iq3_xxs>(-1.0f, 31) == -7.75f);
    assert(scale<Format::iq3_xxs>(2.0f, 17) == 8.50f);
    const auto last = row_offset<Format::iq3_xxs>(experts - 1, width - 1);
    assert(last + row_bytes<Format::iq3_xxs> == experts * expert_bytes<Format::iq3_xxs>);
    assert(row_offset<Format::iq3_xxs>(11, width - 1) + row_bytes<Format::iq3_xxs> == row_offset<Format::iq3_xxs>(12, 0));
    assert(row_offset<Format::iq3_xxs>(3, 1152) - row_offset<Format::iq3_xxs>(3, 0) == 1152 * row_bytes<Format::iq3_xxs>);
    std::array<uint8_t, row_bytes<Format::iq3_xxs>> tail{};
    const auto* final_block = tail.data() + row_bytes<Format::iq3_xxs> - block_bytes<Format::iq3_xxs>;
    const auto decoded = unpack<Format::iq3_xxs>(final_block, 31);
    assert(decoded.grid == 0 && decoded.signs == 0 && decoded.twice_scale == 1);
    for (uint32_t i = 0; i < 32; ++i) {
        check_iq2<Format::iq2_xxs>(i, 192 + i, i * 3, i % 16, 0);
        check_iq2<Format::iq2_xs>(i, 448 + i, i * 3, i % 16, 0);
        check_iq2<Format::iq2_s>(i, 992 + i, 224 + i, i % 16, 3);
    }
    check_down();
    std::puts("six expert formats: exact packed fields, levels, scales and final-row coverage");
}
