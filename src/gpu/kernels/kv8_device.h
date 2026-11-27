#pragma once
#include "kv8.h"

namespace ink_kv8 {
static_assert(HD == 128);

__device__ __forceinline__ signed char *row(half *p) { return reinterpret_cast<signed char *>(p); }
__device__ __forceinline__ const signed char *row(const half *p) { return reinterpret_cast<const signed char *>(p); }

__device__ __forceinline__ float4 load4(const half *base, uint d) {
    const auto *p = row(base);
    const float s = scale(stored_code(p));
    return make_float4(p[d] * s, p[d + 1] * s, p[d + 2] * s, p[d + 3] * s);
}

__device__ __forceinline__ float2 store(half *key, half *value, uint tid, float k, float v) {
    __shared__ float maxima[2][4];
    __shared__ unsigned codes[2];
    const float km = simd_max(fabsf(k)), vm = simd_max(fabsf(v));
    if ((tid & 31) == 0) { maxima[0][tid >> 5] = km; maxima[1][tid >> 5] = vm; }
    __syncthreads();
    if (tid < 2) {
        const auto *m = maxima[tid];
        codes[tid] = scale_code(fmaxf(fmaxf(m[0], m[1]), fmaxf(m[2], m[3])));
    }
    __syncthreads();
    const unsigned ck = codes[0], cv = codes[1];
    const float sk = scale(ck), sv = scale(cv);
    const signed char qk = quant(k, sk, ck, tid), qv = quant(v, sv, cv, tid);
    row(key)[tid] = qk;
    row(value)[tid] = qv;
    return make_float2(qk * sk, qv * sv);
}
}
