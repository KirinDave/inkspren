#include "decode_common.h"
#include "routed_gu_layout.h"

namespace {
using namespace ink_routed_gu;
constexpr uint32_t waves = 4;
__device__ const uint32_t grid_iq3_xxs[] = {
#include "iq3-xxs-grid.inc"
};
static_assert(sizeof(grid_iq3_xxs) == 256 * sizeof(uint32_t));
}

// One wave per output row, route slot on the second grid axis. This projects
// the stored IQ3_XXS rows against F32 inputs, without MMQ's Q8 activation cast.
extern "C" __global__ __launch_bounds__(128) void k_routed_gu_iq3_xxs(
    const uint8_t * __restrict__ stack, const float * __restrict__ arena,
    float * __restrict__ gu, uint32_t x_off, uint32_t route_off) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t row = blockIdx.x * waves + threadIdx.x / 32;
    if (row >= width) return;
    const uint32_t slot = blockIdx.y;
    const uint32_t expert = uint32_t(arena[route_off + slot]);
    const uint8_t * weight = stack + row_offset(expert, row);
    const float * x = arena + x_off + lane * 8;
    float sum = 0.0f;
    for (uint32_t b = 0; b < width / block_cols; ++b) {
        const auto * block = weight + b * iq3_xxs_bytes;
        const auto code = iq3_xxs_octet(block, lane);
        const float d = __half2float(__ushort_as_half(uint16_t(le16(block))));
        const uint32_t low = grid_iq3_xxs[code.low_grid];
        const uint32_t high = grid_iq3_xxs[code.high_grid];
        float partial = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            partial = fmaf(float(level(i < 4 ? low : high, code.signs, i)), x[i], partial);
        }
        sum = fmaf(iq3_xxs_scale(d, code.twice_scale), partial, sum);
        x += block_cols;
    }
    sum = simd_sum(sum);
    if (lane == 0) gu[slot * width + row] = sum;
}
