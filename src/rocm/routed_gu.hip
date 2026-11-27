#include "decode_common.h"
#include "routed_gu_layout.h"
#include "routed_codebooks.h"

namespace {
using namespace ink_routed_gu;
constexpr uint32_t waves = 4;
template <Format F>
__device__ __forceinline__ uint64_t grid(uint32_t code) {
    if constexpr (F == Format::iq2_xxs) return grid_iq2_xxs[code];
    if constexpr (F == Format::iq2_xs) return grid_iq2_xs[code];
    if constexpr (F == Format::iq2_s) return grid_iq2_s[code];
    return uint64_t(grid_iq3_xxs[code >> 8]) << 32 | grid_iq3_xxs[code & 255];
}

template <Format F>
__device__ __forceinline__ float gu_dot(const uint8_t *weight, const float *x, uint32_t lane) {
    x += lane * 8;
    float sum = 0.0f;
    for (uint32_t b = 0; b < width / block_cols; ++b) {
        const auto * block = weight + b * block_bytes<F>;
        const auto code = unpack<F>(block, lane);
        const float d = __half2float(__ushort_as_half(uint16_t(le16(block))));
        const uint64_t packed = grid<F>(code.grid);
        const auto low = uint32_t(packed);
        const auto high = uint32_t(packed >> 32);
        float partial = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
            partial = fmaf(float(level(i < 4 ? low : high, code.signs, i)), x[i], partial);
        }
        sum = fmaf(scale<F>(d, code.twice_scale), partial, sum);
        x += block_cols;
    }
    return simd_sum(sum);
}

__device__ __forceinline__ bool valid_route(float id) {
    return id >= 0 && id < experts && truncf(id) == id;
}

template <Format F>
__device__ __forceinline__ void reference_gu(const uint8_t *stack, const float *arena,
    float *gu, uint32_t x_off, uint32_t route_off) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t row = blockIdx.x * waves + threadIdx.x / 32;
    const uint32_t slot = blockIdx.y;
    const float id = arena[route_off + slot];
    const float sum = valid_route(id)
        ? gu_dot<F>(stack + row_offset<F>(uint32_t(id), row), arena + x_off, lane)
        : __int_as_float(0x7fc00000);
    if (lane == 0) gu[slot * width + row] = sum;
}
}

extern "C" __global__ __launch_bounds__(128) void k_routed_gu_iq3_xxs(
    const uint8_t *stack, const float *arena, float *gu, uint32_t x_off, uint32_t route_off) {
    reference_gu<Format::iq3_xxs>(stack, arena, gu, x_off, route_off);
}

namespace {
struct Rows {
    uint32_t x;
    uint32_t routes;
    uint32_t y;
    int32_t stride;
};
static_assert(sizeof(Rows) == 16);

__device__ __forceinline__ float invalid_number() {
    return __int_as_float(0x7fc00000);
}

template <bool Indirect, bool GateUp>
__device__ __forceinline__ const uint8_t *expert_base(const uint8_t *stack,
    const ExpertAddress *addresses, uint32_t id, uint32_t bytes) {
    if constexpr (Indirect) {
        return reinterpret_cast<const uint8_t *>(GateUp ? addresses[id].gu : addresses[id].down);
    } else {
        return stack + id * bytes;
    }
}

template <Format F, bool Indirect>
__device__ __forceinline__ void gate_up(const uint8_t *stack, const ExpertAddress *addresses,
    const float *scales, const float *arena, float *act, Rows rows, float beta, float lbeta,
    float inv_beta, float inv_lbeta) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t row = blockIdx.x * waves + threadIdx.x / 32;
    const uint32_t slot = blockIdx.y;
    const uint32_t token = blockIdx.z;
    const int64_t delta = int64_t(token) * rows.stride;
    const float id = arena[rows.routes + delta + slot];
    float value = invalid_number();
    if (valid_route(id)) {
        const uint32_t expert = uint32_t(id);
        const auto *base = expert_base<Indirect, true>(stack, addresses, expert, expert_bytes<F>);
        if (base) {
            const float *x = arena + rows.x + delta;
            float gate = gu_dot<F>(base + row * row_bytes<F>, x, lane);
            float up = gu_dot<F>(base + (row + hidden) * row_bytes<F>, x, lane);
            if (lane == 0) {
                if (scales) {
                    const float scale = scales[expert];
                    gate *= scale;
                    up *= scale;
                }
                if (isfinite(gate) && isfinite(up)) {
                    const float g = beta * tanhf(gate * inv_beta);
                    const float sigmoid = 1.0f / (1.0f + expf(-gate));
                    value = (g * sigmoid) * (lbeta * tanhf(up * inv_lbeta));
                }
            }
        }
    }
    if (lane == 0) act[(token * slots + slot) * hidden + row] = value;
}

template <Down F>
__device__ __forceinline__ float down_value(const uint8_t *row, uint32_t col) {
    const auto *b = row + col / down_block_cols<F> * down_block_bytes<F>;
    const uint32_t i = col % down_block_cols<F>;
    if constexpr (F == Down::nvfp4) {
        return nvfp4_scale(b[i / 16]) * nvfp4_level(nvfp4_code(b, i));
    } else {
        return __half2float(__ushort_as_half(uint16_t(le16(b)))) * levels_iq4_nl[iq4_nl_code(b, i)];
    }
}

template <Down F, bool Indirect>
__device__ __forceinline__ void down(const uint8_t *stack, const ExpertAddress *addresses,
    const float *arena, const float *act, float *out, Rows rows) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t row = blockIdx.x * waves + threadIdx.x / 32;
    const uint32_t slot = blockIdx.y;
    const uint32_t token = blockIdx.z;
    const uint32_t assignment = token * slots + slot;
    const float id = arena[rows.routes + int64_t(token) * rows.stride + slot];
    float sum = invalid_number();
    if (valid_route(id)) {
        const auto *base = expert_base<Indirect, false>(stack, addresses, uint32_t(id), width * down_row_bytes<F>);
        if (base) {
            const auto *w = base + row * down_row_bytes<F>;
            const float *x = act + assignment * hidden;
            sum = 0.0f;
            for (uint32_t col = lane; col < hidden; col += 32) {
                sum = fmaf(down_value<F>(w, col), x[col], sum);
            }
            sum = simd_sum(sum);
        }
    }
    if (lane == 0) out[assignment * width + row] = sum;
}
}  // namespace

#define GU(format, mode, indirect) \
    extern "C" __global__ __launch_bounds__(128) void k_routed_gu_##format##_##mode( \
        const uint8_t *stack, const ExpertAddress *addresses, const float *scales, \
        const float *arena, float *act, Rows rows, float beta, float lbeta, float inv_beta, float inv_lbeta) { \
        gate_up<Format::format, indirect>(stack, addresses, scales, arena, act, rows, beta, lbeta, inv_beta, inv_lbeta); \
    }
#define GU_FORMAT(format) GU(format, direct, false) GU(format, indirect, true)
GU_FORMAT(iq2_xxs)
GU_FORMAT(iq2_xs)
GU_FORMAT(iq2_s)
GU_FORMAT(iq3_xxs)
#undef GU_FORMAT
#undef GU

#define DOWN(format, mode, indirect) \
    extern "C" __global__ __launch_bounds__(128) void k_routed_down_##format##_##mode( \
        const uint8_t *stack, const ExpertAddress *addresses, const float *arena, const float *act, float *out, Rows rows) { \
        down<Down::format, indirect>(stack, addresses, arena, act, out, rows); \
    }
DOWN(nvfp4, direct, false)
DOWN(nvfp4, indirect, true)
DOWN(iq4_nl, direct, false)
DOWN(iq4_nl, indirect, true)
#undef DOWN

extern "C" __global__ __launch_bounds__(128) void k_routed_reduce(
    const float *scales, const float *down, float *arena, uint32_t *failed, Rows rows) {
    const uint32_t token = blockIdx.y;
    const uint32_t col = blockIdx.x * 128 + threadIdx.x;
    const int64_t delta = int64_t(token) * rows.stride;
    const float *routes = arena + rows.routes + delta;
    const float *values = down + token * slots * width + col;
    float sum = 0.0f;
    bool valid = true;
    #pragma unroll
    for (uint32_t s = 0; s < slots; ++s) {
        const float id = routes[s];
        valid &= valid_route(id);
        for (uint32_t p = 0; p < s; ++p) valid &= id != routes[p];
        if (!valid) continue;
        const float d = values[s * width];
        const float weighted = (scales ? d * scales[uint32_t(id)] : d) * routes[slots + s];
        sum = s == 0 ? weighted : sum + weighted;
    }
    valid &= isfinite(sum);
    if (__ballot(!valid) && (threadIdx.x & 31) == 0) atomicOr(failed, 1u);
    arena[rows.y + delta + col] = valid ? sum : invalid_number();
}
