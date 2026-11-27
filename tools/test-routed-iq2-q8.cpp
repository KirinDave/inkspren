#include "routed_iq2_q8.h"
#include "ggml.h"

#include <array>
#include <cassert>
#include <cstdio>

using namespace ink_routed_gu;

namespace {

void store_le(uint8_t *dst, uint32_t value, uint32_t size) {
    for (uint32_t i = 0; i < size; ++i) dst[i] = uint8_t(value >> (8 * i));
}

int signed_byte(uint32_t word, uint32_t byte) {
    const int val = (word >> (8 * byte)) & 255;
    return val < 128 ? val : val - 256;
}

template <Format F>
void check_family(ggml_type type) {
    constexpr uint32_t entries = F == Format::iq2_xxs ? 256 : F == Format::iq2_xs ? 512 : 1024;
    constexpr uint32_t scale_cols = iq2_q8_scale_cols<F>;
    static_assert(scale_cols == (F == Format::iq2_xxs ? 32 : 16));
    const auto *traits = ggml_get_type_traits(type);
    assert(traits->blck_size == block_cols && traits->type_size == block_bytes<F>);
    constexpr uint16_t scales[]{0x3800, 0xbc00, 0x0000, 0x0001, 0x7bff};
    using Block = std::array<uint8_t, block_bytes<F>>;
    for (uint32_t plane = 0; plane < 8; ++plane) {
        for (uint32_t base = 0; base < entries; base += 32) {
            alignas(2) Block packed{};
            const uint16_t half = scales[(base / 32 + plane) % std::size(scales)];
            store_le(packed.data(), half, 2);
            for (uint32_t g = 0; g < 8; ++g) {
                const uint32_t low = (g + plane) % 16;
                const uint32_t high = 15 - low;
                uint32_t meta = low << 28;
                for (uint32_t j = 0; j < 4; ++j) {
                    const uint32_t o = g * 4 + j;
                    // Vary the packed high fields within one IQ2_S qh byte.
                    const uint32_t index = (base + o + 256 * j) % entries;
                    const uint32_t signs = (1 + 31 * plane + 17 * o) & (F == Format::iq2_s ? 255 : 127);
                    if constexpr (F == Format::iq2_xxs) {
                        packed[2 + 8 * g + j] = uint8_t(index);
                        meta |= signs << (7 * j);
                    } else if constexpr (F == Format::iq2_xs) {
                        store_le(packed.data() + 2 + 2 * o, (signs << 9) | index, 2);
                    } else {
                        packed[2 + o] = uint8_t(index);
                        packed[34 + o] = uint8_t(signs);
                        packed[66 + g] |= (index >> 8) << (2 * j);
                    }
                }
                if constexpr (F == Format::iq2_xxs) {
                    store_le(packed.data() + 6 + 8 * g, meta, 4);
                } else {
                    packed[block_bytes<F> - 8 + g] = uint8_t((high << 4) | low);
                }
            }
            std::array<float, block_cols> oracle{};
            traits->to_float(packed.data(), oracle.data(), block_cols);
            const float block_scale = ggml_fp16_to_fp32(half);
            for (bool zero : {false, true}) {
                double projection = 0;
                double want = 0;
                for (uint32_t start = 0; start < block_cols; start += scale_cols) {
                    const float act_scale = zero ? 0.0f : 0.03125f * float(1 + start / 32);
                    const float d = scale<F>(block_scale, unpack<F>(packed.data(), start / 8).twice_scale);
                    int dot = 0;
                    for (uint32_t k = start; k < start + scale_cols; k += 8) {
                        const auto words = decode_iq2_octet<F>(packed.data(), k / 8);
                        for (uint32_t j = 0; j < 8; ++j) {
                            const auto w = signed_byte(uint32_t(words[j / 4]), j % 4);
                            assert(float(w) * d == oracle[k + j]);
                            const int x = zero ? 0 : int(((k + j) * 41 + plane) % 255) - 127;
                            dot += w * x;
                            want += double(oracle[k + j]) * (x * double(act_scale));
                        }
                    }
                    projection += double(dot) * d * act_scale;
                }
                // Expert scale is downstream of the loader, not part of the K-group scale.
                for (double expert_scale : {1.0, 0.375}) {
                    assert(projection * expert_scale == want * expert_scale);
                }
            }
        }
    }
    std::printf("%s: %u blocks, %u K-scale intervals, signed bytes and dots match pinned GGML\n",
                traits->type_name, entries / 4, entries / 4 * (block_cols / scale_cols));
}

} // namespace

int main() {
    check_family<Format::iq2_xxs>(GGML_TYPE_IQ2_XXS);
    check_family<Format::iq2_xs>(GGML_TYPE_IQ2_XS);
    check_family<Format::iq2_s>(GGML_TYPE_IQ2_S);
}
