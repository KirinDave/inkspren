#pragma once

#include "gpu_compat.h"

using uchar = unsigned char;
using ushort = unsigned short;
using uint = unsigned int;
using ulong = uint64_t;
using half = __half;
using kv_t = half;

constexpr int E = 2304, NH = 24, NKV = 8, HD = 128, NREL = 16;
constexpr int EXT = 1024, NEXP = 128, TOPK = 8, FF = 1152;
__device__ __forceinline__ float rms_gain(const float *partials, uint n, float eps) {
    float ss = 0;
    for (uint i = 0; i < n; i++) ss += partials[i];
    return rsqrtf(ss / E + eps);
}

__device__ __forceinline__ float rms_weighted(float x, float gain, float w) {
    return x * gain * w;
}

__device__ __forceinline__ float moe_post_conv(const float *w, float h0, float h1, float h2,
                                              float y) {
    return w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * y;
}

__device__ __forceinline__ float moe_post_output(float residual, float y, float conv) {
    return residual + (y + conv) * 0.4472135954999579f;
}

__device__ __forceinline__ void moe_post_channel(float *h, const float *w, float residual,
                                                float *out, float y) {
    const float h0 = h[0], h1 = h[1], h2 = h[2];
    const float conv = moe_post_conv(w, h0, h1, h2, y);
    h[0] = h1; h[1] = h2; h[2] = y;
    *out = moe_post_output(residual, y, conv);
}

constexpr float QK_CLIP = 22.627416610717773f, REL_CLIP = 8.0f;

namespace ink_quant {
constexpr int QK8_0 = 32, QK_K = 256;

struct block_q4_K { half d, dmin; uchar scales[12], qs[128]; };
struct block_q5_K { half d, dmin; uchar scales[12], qh[32], qs[128]; };
struct block_q6_K { uchar ql[128], qh[64]; int8_t scales[16]; half d; };
struct block_q8_0 { half d; int8_t qs[32]; };
struct block_q5_0 { half d; uchar qh[4], qs[16]; };
static_assert(sizeof(block_q4_K) == 144 && sizeof(block_q6_K) == 210);
static_assert(sizeof(block_q5_K) == 176 && offsetof(block_q5_K, scales) == 4
              && offsetof(block_q5_K, qh) == 16 && offsetof(block_q5_K, qs) == 48);
static_assert(sizeof(block_q8_0) == 34 && sizeof(block_q5_0) == 22);
} // namespace ink_quant

// Mirrors abi.rs Seg: 20 32-bit fields (in2_off/norm_off/ss_* are packed for other dispatches)
struct alignas(4) Seg {
    uint w_lo, w_hi, row_bytes, wtype;
    uint nrows, K, tg_start, in_off;
    int in2_off, norm_off, ss_off, ss_n;
    uint out_off, epi; int res_off; uint cs_off;
    uint convw_off, weight_src, pad1, pad2;
};
static_assert(sizeof(Seg) == 80 && offsetof(Seg, weight_src) == 68);

// Mirrors abi.rs MvArgs; eps and the post/ctr/bias_off/sel_off/wscale half feed the dropped
// fused top-k, kept for the Rust layout
struct alignas(4) MvArgs {
    uint nseg; float eps; uint post, ctr, bias_off, sel_off; float wscale; uint tstride;
    Seg seg[12];
};
static_assert(sizeof(MvArgs) == 992);

struct FfnRouterArgs {
    Seg router;
    uint ss_off, norm_w, expert_x_off;
};
static_assert(sizeof(FfnRouterArgs) == 92);

struct MvQ8Args {
    MvArgs mv;
    uint tokens;
};
static_assert(sizeof(MvQ8Args) == 996);

// Mirrors abi.rs. Routing and expert projections share the scalar layout.
struct MoeArgs {
    uint logits_off, bias_off, sel_off, x_off;
    int norm_off, ss_off, ss_n; float eps;
    uint gu_lo, gu_hi, gu_expert_bytes, gu_row_bytes;
    uint act_off; float wscale, beta, lbeta;
    uint dn_lo, dn_hi, dn_expert_bytes, dn_row_bytes;
    uint dn_type, out_off; int res_off; uint cs_off;
    uint convw_off, pad0, pad1, pad2;
};
static_assert(sizeof(MoeArgs) == 112);

// A is a contiguous slice of the activation arena, measured in f32 elements. Chronological
// token zero is at arena_base; later tokens occupy progressively lower addresses.
struct MoeBatchArgs {
    MoeArgs moe;
    uint arena_base, arena_stride, token_count, sum_off;

    __device__ __forceinline__ float *arena(float *A, uint token) const {
        return A + (arena_base - token * arena_stride);
    }
};
static_assert(sizeof(MoeBatchArgs) == 128);

struct HotWeights {
    uint gu_lo, gu_hi, dn_lo, dn_hi, mask0, mask1, mask2, mask3;

    __device__ __forceinline__ const uchar *expert(const uchar *fallback, uint id, uint stride,
                                                   uint lo, uint hi) const {
        const ulong lower = (ulong(mask1) << 32) | mask0;
        const ulong upper = (ulong(mask3) << 32) | mask2;
        const ulong mask = id < 64 ? lower : upper;
        const ulong bit = ulong(1) << (id & 63);
        if (!(mask & bit)) return fallback;
        const uint rank = __popcll(mask & (bit - 1)) + (id < 64 ? 0 : __popcll(lower));
        return reinterpret_cast<const uchar *>((ulong(hi) << 32) | lo) + ulong(rank) * stride;
    }
};

template <typename T> struct HotArgs { HotWeights hot; T moe; };
static_assert(sizeof(HotWeights) == 32);
static_assert(sizeof(HotArgs<MoeArgs>) == 144 && sizeof(HotArgs<MoeBatchArgs>) == 160);

struct alignas(16) ArgPack { uchar bytes[1024]; };

#ifdef INK_PREFILL_GRAPH
#define INK_PACK_PARAM [[maybe_unused]] const ArgPack *graph_args
#define packed_args (*graph_args)
#else
#define INK_PACK_PARAM [[maybe_unused]] ArgPack packed_args
#endif
#define INK_KERNEL(name) extern "C" __global__ void name( \
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB, \
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS, \
    [[maybe_unused]] int *toks, INK_PACK_PARAM)

// Host layouts contain only 32-bit scalars and arrays of them.
template <class T>
__device__ __forceinline__ T arg(const ArgPack &pack, uint index = 0) {
    static_assert(sizeof(T) <= sizeof(ArgPack));
    T value;
    ink_memcpy(&value, pack.bytes + sizeof(T) * index, sizeof(T));
    return value;
}

template <class To, class From>
__device__ __forceinline__ To as_type(From value) {
    static_assert(sizeof(To) == sizeof(From));
#if defined(__HIPCC__) && !defined(__CUDACC__)
    return __builtin_bit_cast(To, value);
#else
    To out;
    ink_memcpy(&out, &value, sizeof(To));
    return out;
#endif
}

__device__ inline float bf16f(ushort value) { return __uint_as_float(uint(value) << 16); }
__device__ inline float sigm(float value) { return 1.0f / (1.0f + expf(-value)); }
__device__ inline float dot(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

template <class T>
__device__ inline T clamp(T value, T lo, T hi) { return min(max(value, lo), hi); }

template <class T>
__device__ __forceinline__ T simd_shuffle(T value, int lane) { return ink_shfl32(value, lane); }
template <class T>
__device__ __forceinline__ T simd_shuffle_xor(T value, int lane) { return ink_shfl_xor32(value, lane); }
template <class T>
__device__ __forceinline__ T simd_sum(T value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) value += simd_shuffle_xor(value, offset);
    return value;
}
template <class T>
__device__ __forceinline__ T simd_max(T value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) value = max(value, simd_shuffle_xor(value, offset));
    return value;
}
template <class T>
__device__ __forceinline__ T simd_min(T value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) value = min(value, simd_shuffle_xor(value, offset));
    return value;
}

__device__ inline float tg_sum(float value, float *shared, uint wave, uint lane, uint waves) {
    value = simd_sum(value);
    __syncthreads();
    if (lane == 0) shared[wave] = value;
    __syncthreads();
    return simd_sum(lane < waves ? shared[lane] : 0.0f);
}
__device__ inline float tg_max(float value, float *shared, uint wave, uint lane, uint waves) {
    value = simd_max(value);
    __syncthreads();
    if (lane == 0) shared[wave] = value;
    __syncthreads();
    return simd_max(lane < waves ? shared[lane] : -INFINITY);
}
