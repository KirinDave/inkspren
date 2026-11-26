#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

using uchar = unsigned char;
using ushort = unsigned short;
using uint = unsigned int;
using ulong = uint64_t;
using half = __half;
using kv_t = half;

constexpr int E = 2304, NH = 24, NKV = 8, HD = 128, NREL = 16;
constexpr int EXT = 1024, NEXP = 128, TOPK = 8, FF = 1152;
constexpr float QK_CLIP = 22.627416610717773f, REL_CLIP = 8.0f;

namespace ink_quant {
struct block_q4_K { half d, dmin; uchar scales[12], qs[128]; };
struct block_q6_K { uchar ql[128], qh[64]; int8_t scales[16]; half d; };
struct block_q8_0 { half d; int8_t qs[32]; };
struct block_q5_0 { half d; uchar qh[4], qs[16]; };
static_assert(sizeof(block_q4_K) == 144 && sizeof(block_q6_K) == 210);
static_assert(sizeof(block_q8_0) == 34 && sizeof(block_q5_0) == 22);
} // namespace ink_quant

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

struct alignas(16) ArgPack { uchar bytes[1024]; };

#define INK_KERNEL(name) extern "C" __global__ void name( \
    [[maybe_unused]] const uchar *W, [[maybe_unused]] const uchar *PB, \
    [[maybe_unused]] float *A, [[maybe_unused]] half *KV, [[maybe_unused]] float *CS, \
    [[maybe_unused]] int *toks, [[maybe_unused]] ArgPack packed_args)

// Host layouts contain only 32-bit scalars and arrays of them.
template <class T>
__device__ __forceinline__ T arg(const ArgPack &pack, uint index = 0) {
    static_assert(sizeof(T) <= sizeof(ArgPack));
    T value;
    __builtin_memcpy(&value, pack.bytes + sizeof(T) * index, sizeof(T));
    return value;
}

template <class To, class From>
__device__ __forceinline__ To as_type(From value) {
    static_assert(sizeof(To) == sizeof(From));
    return __builtin_bit_cast(To, value);
}

__device__ inline float bf16f(ushort value) { return __uint_as_float(uint(value) << 16); }
__device__ inline float sigm(float value) { return 1.0f / (1.0f + expf(-value)); }
__device__ inline float dot(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

template <class T>
__device__ inline T clamp(T value, T lo, T hi) { return min(max(value, lo), hi); }

template <class T>
__device__ __forceinline__ T simd_shuffle(T value, int lane) { return __shfl(value, lane, 32); }
template <class T>
__device__ __forceinline__ T simd_shuffle_xor(T value, int lane) { return __shfl_xor(value, lane, 32); }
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
