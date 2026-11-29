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
struct CodebookLds {
    __device__ __forceinline__ void load(uint32_t) {}
    __device__ __forceinline__ uint64_t lookup(uint32_t code) const {
        if constexpr (F == Format::iq2_xxs) return grid_iq2_xxs[code];
        if constexpr (F == Format::iq2_xs) return grid_iq2_xs[code];
        return 0;
    }
};

template <>
struct CodebookLds<Format::iq3_xxs> {
    uint32_t lut[256];
    __device__ __forceinline__ void load(uint32_t tid) {
        lut[tid] = grid_iq3_xxs[tid];
        lut[tid + 128u] = grid_iq3_xxs[tid + 128u];
        __syncthreads();
    }
    __device__ __forceinline__ uint64_t lookup(uint32_t code) const {
        return uint64_t(lut[code >> 8]) << 32 | lut[code & 255u];
    }
};

template <>
struct CodebookLds<Format::iq2_s> {
    uint64_t lut[1024];
    __device__ __forceinline__ void load(uint32_t tid) {
        const uint4 *src = reinterpret_cast<const uint4 *>(grid_iq2_s);
        uint4 *dst = reinterpret_cast<uint4 *>(lut);
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            dst[i * 128u + tid] = src[i * 128u + tid];
        }
        __syncthreads();
    }
    __device__ __forceinline__ uint64_t lookup(uint32_t code) const {
        return lut[code];
    }
};

template <Format F>
__device__ __forceinline__ float contribution(
    const uint8_t *block, const Q8_1 &q, uint32_t lane, const CodebookLds<F> &cb
) {
    if constexpr (F == Format::iq1_s) {
        const float d = __half2float(__ushort_as_half(uint16_t(le16(block))));
        const auto code = ink_quant::iq1_s_octet(block, lane, d);
        const uint32_t part = lane & 3u;
        int sum = dot4(ink_quant::iq1_s_word(code, 1), q.q[2 * part + 1],
            dot4(ink_quant::iq1_s_word(code, 0), q.q[2 * part]));
        sum += ink_subwarp_xor<4>(sum, 1);
        const int other = ink_subwarp_xor<4>(sum, 2);
        return part == 0 ? (code.scale * q8_d(q)) * float(sum + other) : 0.0f;
    } else {
        const auto code = unpack<F>(block, lane);
        const uint64_t packed = cb.lookup(code.grid);
        const auto w0 = signed_codebook_word(uint32_t(packed), code.signs);
        const auto w1 = signed_codebook_word(uint32_t(packed >> 32), code.signs >> 4);
        const uint32_t part = lane & 3u;
        int sum = dot4(w1, q.q[2 * part + 1], dot4(w0, q.q[2 * part]));
        sum += ink_subwarp_xor<4>(sum, 1);
        const int other = ink_subwarp_xor<4>(sum, 2);
        const int ls = int(code.twice_scale >> 1);
        int ls1 = 0;
        if constexpr (F != Format::iq2_xxs && F != Format::iq3_xxs) {
            ls1 = ink_subwarp_xor<4>(ls, 2);
        }
        if (part != 0) return 0.0f;
        int adjusted;
        if constexpr (F == Format::iq2_xxs) {
            adjusted = (sum + other) * (2 * ls + 1) / 8;
        } else if constexpr (F == Format::iq3_xxs) {
            const int combined = sum + other;
            adjusted = (ls * combined + combined / 2) / 2;
        } else {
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
    __shared__ CodebookLds<F> cb;
    cb.load(threadIdx.x);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * waves + (threadIdx.x >> 5);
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
                const auto &x = q[b * 8 + (lane >> 2)];
                g += contribution<F>(gate + b * block_bytes<F>, x, lane, cb);
                u += contribution<F>(up + b * block_bytes<F>, x, lane, cb);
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
template <Format F, uint32_t TileW>
__device__ __forceinline__ void contribution_multi(
    const uint8_t *block, const Q8_1 *const (&xs)[TileW], uint32_t group_idx,
    uint32_t count, uint32_t lane, const CodebookLds<F> &cb, float (&acc)[TileW]
) {
    const uint32_t part = lane & 3u;
    if constexpr (F == Format::iq1_s) {
        const float d = __half2float(__ushort_as_half(uint16_t(le16(block))));
        const auto code = ink_quant::iq1_s_octet(block, lane, d);
        const uint32_t w0 = ink_quant::iq1_s_word(code, 0);
        const uint32_t w1 = ink_quant::iq1_s_word(code, 1);
        #pragma unroll
        for (uint32_t i = 0; i < TileW; ++i) {
            if (i >= count) break;
            const Q8_1 &q = xs[i][group_idx];
            int sum = dot4(w1, q.q[2 * part + 1], dot4(w0, q.q[2 * part]));
            sum += ink_subwarp_xor<4>(sum, 1);
            const int other = ink_subwarp_xor<4>(sum, 2);
            if (part == 0) acc[i] += (code.scale * q8_d(q)) * float(sum + other);
        }
    } else {
        const auto code = unpack<F>(block, lane);
        const uint64_t packed = cb.lookup(code.grid);
        const auto w0 = signed_codebook_word(uint32_t(packed), code.signs);
        const auto w1 = signed_codebook_word(uint32_t(packed >> 32), code.signs >> 4);
        const int ls = int(code.twice_scale >> 1);
        int ls1 = 0;
        if constexpr (F != Format::iq2_xxs && F != Format::iq3_xxs) {
            ls1 = ink_subwarp_xor<4>(ls, 2);
        }
        const float d = part == 0 ? __half2float(__ushort_as_half(uint16_t(le16(block)))) : 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < TileW; ++i) {
            if (i >= count) break;
            const Q8_1 &q = xs[i][group_idx];
            int sum = dot4(w1, q.q[2 * part + 1], dot4(w0, q.q[2 * part]));
            sum += ink_subwarp_xor<4>(sum, 1);
            const int other = ink_subwarp_xor<4>(sum, 2);
            if (part == 0) {
                int adjusted;
                if constexpr (F == Format::iq2_xxs) {
                    adjusted = (sum + other) * (2 * ls + 1) / 8;
                } else if constexpr (F == Format::iq3_xxs) {
                    const int combined = sum + other;
                    adjusted = (ls * combined + combined / 2) / 2;
                } else {
                    adjusted = (sum * ls + other * ls1 + (sum + other) / 2) / 4;
                }
                acc[i] += (d * q8_d(q)) * float(adjusted);
            }
        }
    }
}

template <Format F>
__device__ __forceinline__ void grouped_gate_up(
    const uint8_t *stack, const ExpertAddress *addresses, const float *scales,
    const Q8_1 *qx, float *act, const uint32_t *perm, const Tile *tiles, const uint32_t *tile_count,
    float beta, float lbeta, float inv_beta, float inv_lbeta
) {
    const uint32_t ti = blockIdx.y;
    if (ti >= *tile_count) return;
    __shared__ CodebookLds<F> cb;
    cb.load(threadIdx.x);
    const Tile tile = tiles[ti];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * waves + (threadIdx.x >> 5);
    const auto *base = addresses ? reinterpret_cast<const uint8_t *>(addresses[tile.expert].gu)
                                 : stack + tile.expert * expert_bytes<F>;
    uint32_t asgn[4]{};
    const Q8_1 *xs[4]{};
    #pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        if (i < tile.count) {
            asgn[i] = perm[tile.first + i];
            xs[i] = qx + (asgn[i] / slots) * (width / 32);
        }
    }
    float g[4]{}, u[4]{};
    if (base) {
        const auto *gate = base + row * row_bytes<F>;
        const auto *up = gate + hidden * row_bytes<F>;
        #pragma unroll
        for (uint32_t b = 0; b < width / block_cols; ++b) {
            const uint32_t g_idx = b * 8 + (lane >> 2);
            contribution_multi<F, 4>(gate + b * block_bytes<F>, xs, g_idx, tile.count, lane, cb, g);
            contribution_multi<F, 4>(up + b * block_bytes<F>, xs, g_idx, tile.count, lane, cb, u);
        }
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            if (i >= tile.count) break;
            g[i] = simd_sum(g[i]);
            u[i] = simd_sum(u[i]);
        }
    }
    if (lane == 0) {
        const float s = scales ? scales[tile.expert] : 1.0f;
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            if (i >= tile.count) break;
            float value = invalid();
            if (base) {
                const float gv = g[i] * s, uv = u[i] * s;
                if (isfinite(gv) && isfinite(uv)) {
                    const float sigmoid = 1.0f / (1.0f + expf(-gv));
                    value = (beta * tanhf(gv * inv_beta) * sigmoid) * (lbeta * tanhf(uv * inv_lbeta));
                }
            }
            act[asgn[i] * hidden + row] = value;
        }
    }
}
} // namespace

extern "C" __global__ __launch_bounds__(128) void k_mmvq_quantize_x_batch(
    const float *arena, uint32_t x, int32_t stride, Q8_1 *q) {
    const uint32_t tok = blockIdx.y;
    quantize<width>(arena + x + int64_t(tok) * stride, q + tok * (width / 32));
}

#define GROUPED_GU(F) \
extern "C" __global__ __launch_bounds__(128) void k_mmvq_grouped_gu_##F( \
    const uint8_t *stack, const ExpertAddress *table, const float *scales, \
    const Q8_1 *qx, float *act, const uint32_t *perm, const Tile *tiles, const uint32_t *count, \
    float beta, float lbeta, float inv_beta, float inv_lbeta) { \
    grouped_gate_up<Format::F>(stack, table, scales, qx, act, perm, tiles, count, \
                               beta, lbeta, inv_beta, inv_lbeta); \
}

GROUPED_GU(iq3_xxs)
GROUPED_GU(iq2_xxs)
GROUPED_GU(iq2_xs)
GROUPED_GU(iq2_s)
GROUPED_GU(iq1_s)
#undef GROUPED_GU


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

namespace {
template <Down F, uint32_t TileW>
__device__ __forceinline__ void down_group_multi(
    const uint8_t *w, const Q8_1 *const (&xs)[TileW], uint32_t group,
    uint32_t count, float (&acc)[TileW]
) {
#if defined(__gfx1201__)
    if constexpr (F == Down::q2_0) {
        const uint8_t *block = w + (group / 2) * down_block_bytes<F>;
        uint32_t packed[2];
        ink_memcpy(packed, block + 2 + (group % 2) * 8, sizeof(packed));
        uint32_t wl[4], wh[4];
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            wl[i] = q2_signed_word((packed[0] >> (8 * i)) & 255);
            wh[i] = q2_signed_word((packed[1] >> (8 * i)) & 255);
        }
        const float d = __half2float(__ushort_as_half(uint16_t(le16(block))));
        #pragma unroll
        for (uint32_t t = 0; t < TileW; ++t) {
            if (t >= count) break;
            const Q8_1 &q = xs[t][group];
            int low = 0, high = 0;
            #pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
                low = dot4(wl[i], q.q[i], low);
                high = dot4(wh[i], q.q[i + 4], high);
            }
            acc[t] += (d * q8_d(q)) * float(low + high);
        }
        return;
    }
#endif
    const uint8_t *block = w + (group * 32 / down_block_cols<F>) * down_block_bytes<F>;
    const uint32_t first = group * 32 % down_block_cols<F>;
    uint32_t wp[8];
    #pragma unroll
    for (uint32_t part = 0; part < 8; ++part) {
        wp[part] = down_q8_word<F>(block, first / 4 + part);
    }
    float d0 = 0.0f, d1 = 0.0f;
    if constexpr (F == Down::nvfp4) {
        d0 = nvfp4_scale(block[first / 16]);
        d1 = nvfp4_scale(block[first / 16 + 1]);
    } else {
        d0 = __half2float(__ushort_as_half(uint16_t(le16(block))));
    }
    #pragma unroll
    for (uint32_t t = 0; t < TileW; ++t) {
        if (t >= count) break;
#if defined(__CUDACC__)
        const Q8_1 q = load_down_group(*reinterpret_cast<const DownQ8Planes *>(xs[t]), group);
#else
        const Q8_1 &q = xs[t][group];
#endif
        int low = 0, high = 0;
        #pragma unroll
        for (uint32_t part = 0; part < 4; ++part) {
            low = dot4(wp[part], q.q[part], low);
            high = dot4(wp[part + 4], q.q[part + 4], high);
        }
        const float dq = q8_d(q);
        if constexpr (F == Down::nvfp4) {
            acc[t] += (d0 * dq) * float(low) + (d1 * dq) * float(high);
        } else {
            acc[t] += (d0 * dq) * float(low + high);
        }
    }
}

template <Down F>
__device__ __forceinline__ void grouped_down(
    const uint8_t *stack, const ExpertAddress *addresses, const Q8_1 *q, float *out,
    const uint32_t *perm, const Tile *tiles, const uint32_t *tile_count
) {
    const uint32_t ti = blockIdx.y;
    if (ti >= *tile_count) return;
    const Tile tile = tiles[ti];
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t row = blockIdx.x * waves + threadIdx.x / 32;
    const auto *base = addresses ? reinterpret_cast<const uint8_t *>(addresses[tile.expert].down)
                                 : stack + tile.expert * width * down_row_bytes<F>;
    uint32_t asgn[4]{};
    const Q8_1 *xs[4]{};
    #pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        if (i < tile.count) {
            asgn[i] = perm[tile.first + i];
            xs[i] = q + asgn[i] * (hidden / 32);
        }
    }
    float sum[4]{};
    if (base) {
        const uint8_t *w = base + row * down_row_bytes<F>;
        down_group_multi<F, 4>(w, xs, lane, tile.count, sum);
        if (lane < hidden / 32 - 32) {
            down_group_multi<F, 4>(w, xs, lane + 32, tile.count, sum);
        }
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            if (i >= tile.count) break;
            sum[i] = simd_sum(sum[i]);
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            if (i >= tile.count) break;
            out[asgn[i] * width + row] = base ? sum[i] : invalid();
        }
    }
}
} // namespace

#define GROUPED_DOWN(F) \
extern "C" __global__ __launch_bounds__(128) void k_mmvq_grouped_down_##F( \
    const uint8_t *stack, const ExpertAddress *table, const Q8_1 *q, float *out, \
    const uint32_t *perm, const Tile *tiles, const uint32_t *count) { \
    grouped_down<Down::F>(stack, table, q, out, perm, tiles, count); \
}

GROUPED_DOWN(iq4_nl)
GROUPED_DOWN(nvfp4)
GROUPED_DOWN(q2_0)
#undef GROUPED_DOWN
