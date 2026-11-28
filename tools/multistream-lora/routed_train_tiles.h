#pragma once

// Included by packed_decode.cu after project_tile's definition. Each block takes
// one contiguous tile for one packed expert; accumulation is shared with the
// single-operand operator and does not depend on sibling occupancy.
namespace {
using ink_routed_gu::Tile;

// The caller binds a validated [experts, outputs, inputs] packed bank. The
// descriptors are generated from the canonical top-k indices of that bank.
template<bool InputGrad, int Type>
__device__ __forceinline__ void grouped_project(
    const float *x, const uint8_t *bank, float *out,
    const Tile *tiles, uint inputs, uint outputs, uint expert_bytes
) {
    const auto tile = tiles[blockIdx.y];
    if (tile.count == 0) return;
    project_tile<InputGrad, Type>(x, bank + size_t(tile.expert) * expert_bytes,
                                  out, tile.first, tile.first + tile.count, inputs, outputs);
}
} // namespace

#define INK_EXPERT_TILES(Type) \
extern "C" __global__ void ink_expert_forward_##Type( \
    const float *x, const uint8_t *bank, float *y, const Tile *tiles, \
    uint inputs, uint outputs, uint expert_bytes) { \
    grouped_project<false, Type>(x, bank, y, tiles, inputs, outputs, expert_bytes); \
} \
extern "C" __global__ void ink_expert_input_grad_##Type( \
    const float *dy, const uint8_t *bank, float *dx, const Tile *tiles, \
    uint inputs, uint outputs, uint expert_bytes) { \
    grouped_project<true, Type>(dy, bank, dx, tiles, inputs, outputs, expert_bytes); \
}
INK_EXPERT_TILES(12)
INK_EXPERT_TILES(16)
INK_EXPERT_TILES(17)
INK_EXPERT_TILES(18)
INK_EXPERT_TILES(20)
INK_EXPERT_TILES(22)
INK_EXPERT_TILES(40)
#undef INK_EXPERT_TILES
