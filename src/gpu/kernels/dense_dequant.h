#pragma once

#include "decode_common.h"
#include "lowbit_quant.h"

namespace ink_quant {

struct block_iq3_xxs { half d; uchar data[96]; };
struct block_iq4_xs { half d; uchar data[134]; };
static_assert(sizeof(block_iq3_xxs) == ink_routed_gu::block_bytes<ink_routed_gu::Format::iq3_xxs>);
static_assert(sizeof(block_iq4_xs) == iq4_xs_bytes);

template <class Block, uint N>
__device__ __forceinline__ void lowbit_weights(const Block &b, uint start, float d, float (&w)[N]) {
    const auto *raw = reinterpret_cast<const uint8_t *>(&b);
    if constexpr (std::is_same_v<Block, block_iq3_xxs>) {
        const auto q = iq3_xxs_octet(raw, start / 8, d);
        #pragma unroll
        for (uint i = 0; i < N; ++i) w[i] = q.scale * iq3_xxs_level(q, start % 8 + i);
    } else {
        static_assert(std::is_same_v<Block, block_iq4_xs>);
        const float scale = iq4_xs_scale(raw, start / 32, d);
        #pragma unroll
        for (uint i = 0; i < N; ++i) w[i] = scale * iq4_xs_level(raw, start + i);
    }
}

__device__ __forceinline__ float2 load_q8_pair(const uchar *w, uint block, uint i) {
    const auto &b = reinterpret_cast<const block_q8_0 *>(w)[block];
    const float d = __half2float(b.d);
    return make_float2(b.qs[i] * d, b.qs[i + 1] * d);
}

// Q5_K scale/min layout and decode derived from llama.cpp/ggml at
// 8a97fa98ab1a454709bbf5ac979661feaeadec40; see docs/ggml-license.txt.
struct ScaleMin { float scale, min; };

__device__ __forceinline__ ScaleMin q5k_scale_min(const block_q5_K &b, uint group, float d, float dmin) {
    const uchar *s = b.scales;
    const uint scale = group < 4 ? s[group] & 63u : (s[group + 4] & 15u) | (s[group - 4] >> 6u) << 4u;
    const uint min = group < 4 ? s[group + 4] & 63u : (s[group + 4] >> 4u) | (s[group] >> 6u) << 4u;
    return {d * scale, dmin * min};
}

// A wave32 lane owns four consecutive columns in each of two adjacent groups.
__device__ __forceinline__ void load_q5k_lane_reg(const block_q5_K &b, uint lane,
                                                  float4 &lo_out, float4 &hi_out) {
    const uint group = 2 * (lane / 8), col = 4 * (lane % 8);
    const float d = __half2float(b.d), dmin = __half2float(b.dmin);
    const auto lo = q5k_scale_min(b, group, d, dmin), hi = q5k_scale_min(b, group + 1, d, dmin);
    const uchar *packed = b.qs + 16 * group + col;
    float lv[4], hv[4];
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const uint extra = b.qh[col + j] >> group;
        const uint q0 = (packed[j] & 15u) | ((extra & 1u) << 4u);
        const uint q1 = (packed[j] >> 4u) | ((extra & 2u) << 3u);
        lv[j] = fmaf(lo.scale, float(q0), -lo.min);
        hv[j] = fmaf(hi.scale, float(q1), -hi.min);
    }
    lo_out = make_float4(lv[0], lv[1], lv[2], lv[3]);
    hi_out = make_float4(hv[0], hv[1], hv[2], hv[3]);
}

__device__ __forceinline__ void load_q5k_lane(const block_q5_K &b, uint lane, float *tile) {
    float4 lo, hi;
    load_q5k_lane_reg(b, lane, lo, hi);
    const uint group = 2 * (lane / 8), col = 4 * (lane % 8);
    float *out = tile + 32 * group + col;
    out[0] = lo.x; out[1] = lo.y; out[2] = lo.z; out[3] = lo.w;
    out[32] = hi.x; out[33] = hi.y; out[34] = hi.z; out[35] = hi.w;
}

__device__ __forceinline__ ScaleMin q4k_scale_min(const block_q4_K &b, uint group, float d, float dmin) {
    const uchar *s = b.scales;
    const uint scale = group < 4 ? s[group] & 63u : (s[group + 4] & 15u) | (s[group - 4] >> 6u) << 4u;
    const uint min = group < 4 ? s[group + 4] & 63u : (s[group + 4] >> 4u) | (s[group] >> 6u) << 4u;
    return {d * scale, dmin * min};
}

__device__ __forceinline__ void load_q4k_lane_reg(const block_q4_K &b, uint lane,
                                                  float4 &lo_out, float4 &hi_out) {
    const uint group = 2 * (lane / 8), col = 4 * (lane % 8);
    const float d = __half2float(b.d), dmin = __half2float(b.dmin);
    const auto lo = q4k_scale_min(b, group, d, dmin), hi = q4k_scale_min(b, group + 1, d, dmin);
    const uchar *packed = b.qs + 16 * group + col;
    float lv[4], hv[4];
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const uint q0 = packed[j] & 15u;
        const uint q1 = packed[j] >> 4u;
        lv[j] = fmaf(lo.scale, float(q0), -lo.min);
        hv[j] = fmaf(hi.scale, float(q1), -hi.min);
    }
    lo_out = make_float4(lv[0], lv[1], lv[2], lv[3]);
    hi_out = make_float4(hv[0], hv[1], hv[2], hv[3]);
}

__device__ __forceinline__ void load_q4k_lane(const block_q4_K &b, uint lane, float *tile) {
    float4 lo, hi;
    load_q4k_lane_reg(b, lane, lo, hi);
    const uint group = 2 * (lane / 8), col = 4 * (lane % 8);
    float *out = tile + 32 * group + col;
    out[0] = lo.x; out[1] = lo.y; out[2] = lo.z; out[3] = lo.w;
    out[32] = hi.x; out[33] = hi.y; out[34] = hi.z; out[35] = hi.w;
}

} // namespace ink_quant
