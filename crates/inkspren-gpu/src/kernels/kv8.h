#pragma once

// Scale code is stored in the low bits of the first eight signed bytes.
#if defined(__HIPCC__) || defined(__CUDACC__)
#define INK_KV8_INLINE __device__ __forceinline__
#else
#include <cmath>
#include <cstdint>
#include <cstring>
#define INK_KV8_INLINE inline
#endif

namespace ink_kv8 {
INK_KV8_INLINE float scale(unsigned code) {
    // Exact IEEE-754 representation of ldexpf(float(8 + (code & 7)), int(code >> 3) - 20):
    // for code in 0..255, exponent = (code >> 3) + 110 in [110..141] (always normal).
    const unsigned bits = (((code >> 3) + 110u) << 23) | ((code & 7u) << 20);
#if defined(__HIPCC__) || defined(__CUDACC__)
    return __uint_as_float(bits);
#else
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

INK_KV8_INLINE unsigned scale_code(float maximum) {
    // Exact O(1) equivalent of the bounded search for the smallest code in 0..255
    // with scale(code) * 126.0f >= maximum.
    if (!(maximum > 0.0f)) return 0u;
    const float need = maximum * (1.0f / 126.0f);
    unsigned u;
#if defined(__HIPCC__) || defined(__CUDACC__)
    u = __float_as_uint(need);
#else
    std::memcpy(&u, &need, sizeof(u));
#endif
    int code = int((u >> 20) & 0x7FFu) - (110 << 3);
    if ((u & 0xFFFFFu) != 0u) ++code;
    if (code < 0) code = 0;
    else if (code > 255) code = 255;
    if (code > 0 && !(scale(unsigned(code - 1)) * 126.0f < maximum)) --code;
    else if (code < 255 && scale(unsigned(code)) * 126.0f < maximum) ++code;
    return unsigned(code);
}

INK_KV8_INLINE signed char quant(float value, float s, unsigned code, unsigned lane) {
    const int bit = lane < 8 ? int((code >> (7 - lane)) & 1) : 0;
    const float limit = lane < 8 && !bit ? 126.0f : 127.0f;
    const float y = fminf(fmaxf(value / s, -limit), limit);
    const float q = lane < 8 ? 2.0f * rintf((y - float(bit)) * 0.5f) + float(bit) : rintf(y);
    return static_cast<signed char>(fminf(fmaxf(q, -limit), limit));
}

INK_KV8_INLINE unsigned stored_code(const signed char *p) {
    unsigned lo, hi;
#if defined(__HIPCC__) || defined(__CUDACC__)
    __builtin_memcpy(&lo, p, 4);
    __builtin_memcpy(&hi, p + 4, 4);
#else
    std::memcpy(&lo, p, 4);
    std::memcpy(&hi, p + 4, 4);
#endif
    return ((lo & 1u) << 7) | (((lo >> 8) & 1u) << 6) | (((lo >> 16) & 1u) << 5) | (((lo >> 24) & 1u) << 4)
         | ((hi & 1u) << 3) | (((hi >> 8) & 1u) << 2) | (((hi >> 16) & 1u) << 1) | ((hi >> 24) & 1u);
}
}

#undef INK_KV8_INLINE
