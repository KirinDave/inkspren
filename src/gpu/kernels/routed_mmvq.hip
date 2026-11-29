#include "decode_common.h"
#include "routed_mmvq.h"
#include "lowbit_quant.h"
#include "routed_down_q8_layout.h"
#include "routed_q8.h"

namespace {
using namespace ink_mmvq;
constexpr uint32_t waves = 4;

struct Q8_1 {
    uint32_t ds;
    uint32_t q[8];
};
static_assert(sizeof(Q8_1) == 36);

__device__ __forceinline__ float q8_d(const Q8_1 &q) {
    return __half2float(__ushort_as_half(uint16_t(q.ds)));
}

__device__ __forceinline__ float invalid() { return __int_as_float(0x7fc00000); }

#if defined(__CUDACC__)
// GU owns an octet per lane; down owns a K32 group per lane. Down's
// nine word planes let adjacent CUDA lanes load adjacent dp4a operands.
struct DownQ8Planes {
    static constexpr uint32_t groups = hidden / 32;
    uint32_t ds[groups];
    uint32_t q[8][groups];
};
static_assert(sizeof(DownQ8Planes) == DownQ8Planes::groups * sizeof(Q8_1));

__device__ __forceinline__ Q8_1 load_down_group(const DownQ8Planes &x, uint32_t group) {
    Q8_1 q;
    q.ds = x.ds[group];
    #pragma unroll
    for (uint32_t i = 0; i < 8; ++i) q.q[i] = x.q[i][group];
    return q;
}

// Each eight-lane subgroup publishes one K32 group.
template <uint32_t Width, bool Down = false>
#else
template <uint32_t Width>
#endif
__device__ __forceinline__ void quantize(const float *x, Q8_1 *out) {
    const uint32_t part = threadIdx.x % 8;
    const uint32_t group = blockIdx.x * 16 + threadIdx.x / 8;
    if (group >= Width / 32) return;
    float values[4];
    ink_memcpy(values, x + group * 32 + 4 * part, sizeof(values));
    float high = 0.0f;
    uint32_t bad = 0;
    for (float v : values) {
        high = fmaxf(high, fabsf(v));
        bad |= !isfinite(v);
    }
    for (uint32_t step = 4; step != 0; step /= 2) {
        high = fmaxf(high, ink_subwarp_xor<8>(high, int(step)));
        bad |= ink_subwarp_xor<8>(bad, int(step));
    }
    const float d = bad ? invalid() : high / 127.0f;
    uint32_t word = 0;
    int sum = 0;
    if (!bad && high != 0.0f) {
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            const int q = q8_round(d > 0.0f ? values[i] / d : (values[i] / high) * 127.0f);
            word = insert_byte(word, q, i);
            sum += q;
        }
    }
    for (uint32_t step = 4; step != 0; step /= 2) sum += ink_subwarp_xor<8>(sum, int(step));
#if defined(__CUDACC__)
    if constexpr (Down) reinterpret_cast<DownQ8Planes *>(out)->q[part][group] = word;
    else
#endif
        out[group].q[part] = word;
    if (part == 0) {
        const auto ds = uint32_t(__half_as_ushort(__float2half_rn(d)))
                      | (uint32_t(__half_as_ushort(__float2half_rn(d * float(sum)))) << 16);
#if defined(__CUDACC__)
        if constexpr (Down) reinterpret_cast<DownQ8Planes *>(out)->ds[group] = ds;
        else
#endif
            out[group].ds = ds;
    }
}

__device__ __forceinline__ int dot4(uint32_t a, uint32_t b, int sum = 0) {
    return ink_dot4_s8(a, b, sum);
}

template <Format F>
__device__ __forceinline__ uint64_t grid(uint32_t code) {
    if constexpr (F == Format::iq2_xxs) return grid_iq2_xxs[code];
    if constexpr (F == Format::iq2_xs) return grid_iq2_xs[code];
    if constexpr (F == Format::iq2_s) return grid_iq2_s[code];
    return uint64_t(grid_iq3_xxs[code >> 8]) << 32 | grid_iq3_xxs[code & 255];
}

template <Format F>
__device__ __forceinline__ float contribution(const uint8_t *block, const Q8_1 &q, uint32_t lane) {
    if constexpr (F == Format::iq1_s) {
        const float d = __half2float(__ushort_as_half(uint16_t(le16(block))));
        const auto code = ink_quant::iq1_s_octet(block, lane, d);
        const uint32_t part = lane % 4;
        int sum = dot4(ink_quant::iq1_s_word(code, 1), q.q[2 * part + 1],
            dot4(ink_quant::iq1_s_word(code, 0), q.q[2 * part]));
        sum += ink_subwarp_xor<4>(sum, 1);
        const int other = ink_subwarp_xor<4>(sum, 2);
        return part == 0 ? (code.scale * q8_d(q)) * float(sum + other) : 0.0f;
    } else {
        const auto code = unpack<F>(block, lane);
        const uint64_t packed = grid<F>(code.grid);
        const auto w0 = signed_codebook_word(uint32_t(packed), code.signs);
        const auto w1 = signed_codebook_word(uint32_t(packed >> 32), code.signs >> 4);
        const uint32_t part = lane % 4;
        int sum = dot4(w1, q.q[2 * part + 1], dot4(w0, q.q[2 * part]));
        sum += ink_subwarp_xor<4>(sum, 1);
        const int other = ink_subwarp_xor<4>(sum, 2);
        if (part != 0) return 0.0f;
        const int ls = int(code.twice_scale / 2);
        int adjusted;
        if constexpr (F == Format::iq2_xxs) {
            adjusted = (sum + other) * (2 * ls + 1) / 8;
        } else if constexpr (F == Format::iq3_xxs) {
            const int combined = sum + other;
            adjusted = (ls * combined + combined / 2) / 2;
        } else {
            const int ls1 = int(unpack<F>(block, lane + 2).twice_scale / 2);
            adjusted = (sum * ls + other * ls1 + (sum + other) / 2) / 4;
        }
        const float d = __half2float(__ushort_as_half(uint16_t(le16(block))));
        return (d * q8_d(q)) * float(adjusted);
    }
}

template <Format F>
__device__ __forceinline__ void gate_up(const uint8_t *stack, const ExpertAddress *addresses,
    const float *scales, const float *routes, const Q8_1 *q, float *act,
    float beta, float lbeta, float inv_beta, float inv_lbeta) {
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t row = blockIdx.x * waves + threadIdx.x / 32;
    const uint32_t slot = blockIdx.y;
    const float id = routes[slot];
    float value = invalid();
    if (valid_route(id)) {
        const auto expert = uint32_t(id);
        const auto *base = addresses ? reinterpret_cast<const uint8_t *>(addresses[expert].gu)
                                     : stack + expert * expert_bytes<F>;
        if (base) {
            const auto *gate = base + row * row_bytes<F>;
            const auto *up = gate + hidden * row_bytes<F>;
            float g = 0.0f, u = 0.0f;
            #pragma unroll
            for (uint32_t b = 0; b < width / block_cols; ++b) {
                const auto &x = q[b * 8 + lane / 4];
                g += contribution<F>(gate + b * block_bytes<F>, x, lane);
                u += contribution<F>(up + b * block_bytes<F>, x, lane);
            }
            g = simd_sum(g);
            u = simd_sum(u);
            if (lane == 0) {
                const float s = scales ? scales[expert] : 1.0f;
                g *= s;
                u *= s;
                if (isfinite(g) && isfinite(u)) {
                    const float sigmoid = 1.0f / (1.0f + expf(-g));
                    value = (beta * tanhf(g * inv_beta) * sigmoid) * (lbeta * tanhf(u * inv_lbeta));
                }
            }
        }
    }
    if (lane == 0) act[slot * hidden + row] = value;
}
} // namespace

extern "C" __global__ __launch_bounds__(128) void k_mmvq_quantize_x(
    const float *arena, uint32_t x, Q8_1 *q) {
    quantize<width>(arena + x, q);
}

#define GU(F) \
extern "C" __global__ __launch_bounds__(128) void k_mmvq_gu_##F( \
    const uint8_t *stack, const ExpertAddress *table, const float *scales, \
    const float *arena, uint32_t routes, const Q8_1 *q, float *act, \
    float beta, float lbeta, float inv_beta, float inv_lbeta) { \
    gate_up<Format::F>(stack, table, scales, arena + routes, q, act, beta, lbeta, inv_beta, inv_lbeta); \
}

GU(iq3_xxs)
GU(iq2_xxs)
GU(iq2_xs)
GU(iq2_s)
GU(iq1_s)


namespace {
template <Down F>
__device__ __forceinline__ float down_group(const uint8_t *w, const Q8_1 &q, uint32_t group) {
#if defined(__gfx1201__)
    if constexpr (F == Down::q2_0) {
        const uint8_t *block = w + (group / 2) * down_block_bytes<F>;
        uint32_t packed[2];
        ink_memcpy(packed, block + 2 + (group % 2) * 8, sizeof(packed));
        int low = 0, high = 0;
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            low = dot4(q2_signed_word((packed[0] >> (8 * i)) & 255), q.q[i], low);
            high = dot4(q2_signed_word((packed[1] >> (8 * i)) & 255), q.q[i + 4], high);
        }
        const float d = __half2float(__ushort_as_half(uint16_t(le16(block))));
        return (d * q8_d(q)) * float(low + high);
    }
#endif
    const uint8_t *block = w + (group * 32 / down_block_cols<F>) * down_block_bytes<F>;
    const uint32_t first = group * 32 % down_block_cols<F>;
    int low = 0, high = 0;
    #pragma unroll
    for (uint32_t part = 0; part < 8; ++part) {
        const uint32_t packed = down_q8_word<F>(block, first / 4 + part);
        if (part < 4) low = dot4(packed, q.q[part], low);
        else high = dot4(packed, q.q[part], high);
    }
    if constexpr (F == Down::nvfp4) {
        const float d0 = nvfp4_scale(block[first / 16]);
        const float d1 = nvfp4_scale(block[first / 16 + 1]);
        const float d = q8_d(q);
        return (d0 * d) * float(low) + (d1 * d) * float(high);
    } else {
        const float d = __half2float(__ushort_as_half(uint16_t(le16(block))));
        return (d * q8_d(q)) * float(low + high);
    }
}

template <Down F>
__device__ __forceinline__ float down_wave(const uint8_t *stack, const ExpertAddress *addresses,
    float id, const Q8_1 *x, uint32_t row, uint32_t lane) {
    if (valid_route(id)) {
        const auto expert = uint32_t(id);
        const auto *base = addresses ? reinterpret_cast<const uint8_t *>(addresses[expert].down)
                                     : stack + expert * width * down_row_bytes<F>;
        if (base) {
            const uint8_t *w = base + row * down_row_bytes<F>;
#if defined(__CUDACC__)
            const auto &planes = *reinterpret_cast<const DownQ8Planes *>(x);
            float sum = down_group<F>(w, load_down_group(planes, lane), lane);
            if (lane < hidden / 32 - 32) {
                sum += down_group<F>(w, load_down_group(planes, lane + 32), lane + 32);
            }
#else
            float sum = down_group<F>(w, x[lane], lane);
            if (lane < hidden / 32 - 32) sum += down_group<F>(w, x[lane + 32], lane + 32);
#endif
            return simd_sum(sum);
        }
    }
    return invalid();
}

template <Down F>
__device__ __forceinline__ void project_down(const uint8_t *stack, const ExpertAddress *addresses,
    const float *routes, const Q8_1 *q, float *out) {
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t row = blockIdx.x * waves + threadIdx.x / 32;
    const uint32_t slot = blockIdx.y;
    const float sum = down_wave<F>(stack, addresses, routes[slot],
                                  q + slot * (hidden / 32), row, lane);
    if (lane == 0) out[slot * width + row] = sum;
}

template <Down F>
__device__ __forceinline__ void project_down_post(const uint8_t *stack,
    const ExpertAddress *addresses, const float *scales, float *arena, uint32_t routes_off,
    uint32_t sum_off, const Q8_1 *q, uint32_t *failed, const uint8_t *pb, float *cs,
    PostOffsets post) {
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t slot = threadIdx.x / 32;
    const uint32_t row = blockIdx.x;
    const float *routes = arena + routes_off;
    __shared__ float values[slots];
    const float raw = down_wave<F>(stack, addresses, routes[slot],
                                  q + slot * (hidden / 32), row, lane);
    if (lane == 0) values[slot] = raw;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum;
        if (!routed_fold<1>(scales, values, routes, sum)) {
            atomicOr(failed, 1u);
            sum = invalid();
        }
        arena[sum_off + row] = sum;
        moe_post_channel(cs + post.history + 3 * row,
                         reinterpret_cast<const float *>(pb + post.convw) + 4 * row,
                         arena[post.residual + row], arena + post.out + row, sum);
    }
}
} // namespace

extern "C" __global__ __launch_bounds__(128) void k_mmvq_quantize_situ(const float *act, Q8_1 *q) {
    constexpr uint32_t groups = hidden / 32;
#if defined(__CUDACC__)
    quantize<hidden, true>(act + blockIdx.y * hidden, q + blockIdx.y * groups);
#else
    quantize<hidden>(act + blockIdx.y * hidden, q + blockIdx.y * groups);
#endif
}

#define DOWN(F) \
extern "C" __global__ __launch_bounds__(128) void k_mmvq_down_##F( \
    const uint8_t *stack, const ExpertAddress *table, const float *arena, uint32_t routes, \
    const Q8_1 *q, float *out) { \
    project_down<Down::F>(stack, table, arena + routes, q, out); \
}

DOWN(iq4_nl)
DOWN(nvfp4)
DOWN(q2_0)

#define DOWN_POST(F) \
extern "C" __global__ __launch_bounds__(256) void k_mmvq_down_post_##F( \
    const uint8_t *stack, const ExpertAddress *table, const float *scales, float *arena, \
    uint32_t routes, uint32_t sum, const Q8_1 *q, uint32_t *failed, const uint8_t *pb, \
    float *cs, PostOffsets post) { \
    project_down_post<Down::F>(stack, table, scales, arena, routes, sum, q, failed, pb, cs, post); \
}

DOWN_POST(iq4_nl)
DOWN_POST(nvfp4)
DOWN_POST(q2_0)
#undef DOWN_POST
