#include "decode_common.h"
#include "routed_down_q8_layout.h"
#include "routed_q8.h"

namespace {
using namespace ink_routed_gu;

constexpr uint32_t q8_groups = hidden / q8_group_width;
constexpr uint32_t matrix_width = 16;
constexpr uint32_t waves = 4;
static_assert(hidden % 128 == 0 && width % (matrix_width * waves) == 0);

template <Down F>
__device__ __forceinline__ I32x2 down_fragment(const uint8_t *block, uint32_t start) {
    return {int(down_q8_word<F>(block, start)), int(down_q8_word<F>(block, start + 1))};
}

template <Down F, bool Indirect>
__device__ __forceinline__ void project(const uint8_t *stack, const ExpertAddress *addresses,
    const Q8Group *q8, float *out, const uint32_t *perm, Tile tile) {
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t column = lane % matrix_width;
    const uint32_t plane = lane / matrix_width;
    const uint32_t first_row = (blockIdx.x * waves + threadIdx.x / 32) * matrix_width;
    const bool live = column < tile.count;
    const uint32_t assignment = live ? perm[tile.first + column] : 0;
    const auto *base = Indirect
        ? reinterpret_cast<const uint8_t *>(addresses[tile.expert].down)
        : stack + tile.expert * width * down_row_bytes<F>;
    float values[8]{};
    if (base) {
        const auto *w = base + (first_row + column) * down_row_bytes<F>;
        const auto *output_rows = base + (first_row + plane * 8) * down_row_bytes<F>;
        const auto *x = q8 + assignment * q8_groups;
        for (uint32_t k = 0; k < q8_groups; ++k) {
            // IQ4_NL has one scale per K32; NVFP4 has two K16 scales per Q8 scale.
            constexpr uint32_t iq4_bytes = down_block_bytes<Down::iq4_nl>;
            constexpr uint32_t nvfp4_bytes = down_block_bytes<Down::nvfp4>;
            const float d = live ? x[k].d : 0.0f;
            if constexpr (F == Down::iq4_nl) {
                const auto *block = w + k * iq4_bytes;
                const auto a0 = down_fragment<F>(block, plane * 2);
                const auto a1 = down_fragment<F>(block, 4 + plane * 2);
                const auto b0 = live ? q8_words(x[k], plane) : I32x2{};
                const auto b1 = live ? q8_words(x[k], 2 + plane) : I32x2{};
                const auto dots = integer_wmma(a1, b1, integer_wmma(a0, b0, I32x8{}));
                #pragma unroll
                for (uint32_t i = 0; i < 8; ++i) {
                    const auto *scale = output_rows + i * down_row_bytes<F> + k * iq4_bytes;
                    const float dw = __half2float(__ushort_as_half(uint16_t(le16(scale))));
                    values[i] += (float(dots[i]) * dw) * d;
                }
            } else {
                const auto *block = w + (k / 2) * nvfp4_bytes;
                #pragma unroll
                for (uint32_t half = 0; half < 2; ++half) {
                    const uint32_t sub = (k % 2) * 2 + half;
                    const auto a = down_fragment<F>(block, sub * 4 + plane * 2);
                    const auto b = live ? q8_words(x[k], half * 2 + plane) : I32x2{};
                    const auto dots = integer_wmma(a, b, I32x8{});
                    #pragma unroll
                    for (uint32_t i = 0; i < 8; ++i) {
                        const auto *scale = output_rows + i * down_row_bytes<F> + (k / 2) * nvfp4_bytes;
                        const float dw = nvfp4_scale(scale[sub]);
                        values[i] += (float(dots[i]) * dw) * d;
                    }
                }
            }
        }
    }
    if (live) {
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            out[assignment * width + first_row + plane * 8 + i] =
                base ? values[i] : __int_as_float(0x7fc00000);
        }
    }
}
} // namespace

extern "C" __global__ __launch_bounds__(128) void k_routed_down_quant_q8(const float *act,
    Q8Group *q8, const uint32_t *perm, const Tile *tiles, const uint32_t *counts,
    uint32_t sparse_capacity) {
    const uint32_t group = blockIdx.x * 4 + threadIdx.x / 32;
    const uint32_t token = (threadIdx.x % 32) / 8;
    const uint32_t part = threadIdx.x % 8;
    for (uint32_t y = blockIdx.y; y < counts[1]; y += gridDim.y) {
        const auto tile = tiles[sparse_capacity + y];
        // Only published matrix assignments have an SiTU row to read here.
        for (uint32_t t = token; t < tile.count; t += 4) {
            const uint32_t assignment = perm[tile.first + t];
            quantize_q8_part(act + assignment * hidden + group * q8_group_width,
                             q8[assignment * q8_groups + group], part);
        }
    }
}

#define DOWN_MMQ(format, mode, indirect) \
    extern "C" __global__ __launch_bounds__(128) void k_routed_down_mmq_##format##_##mode( \
        const uint8_t *stack, const ExpertAddress *addresses, const Q8Group *q8, float *out, \
        const uint32_t *perm, const Tile *tiles, const uint32_t *counts, uint32_t sparse_capacity) { \
        for (uint32_t y = blockIdx.y; y < counts[1]; y += gridDim.y) { \
            project<Down::format, indirect>(stack, addresses, q8, out, perm, tiles[sparse_capacity + y]); \
        } \
    }
DOWN_MMQ(iq4_nl, direct, false)
DOWN_MMQ(iq4_nl, indirect, true)
DOWN_MMQ(nvfp4, direct, false)
DOWN_MMQ(nvfp4, indirect, true)
#undef DOWN_MMQ
