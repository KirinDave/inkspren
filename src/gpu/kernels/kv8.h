#pragma once

// Scale code is stored in the low bits of the first eight signed bytes.
#if defined(__HIPCC__) || defined(__CUDACC__)
#define INK_KV8_INLINE __device__ __forceinline__
#else
#include <cmath>
#define INK_KV8_INLINE inline
#endif

namespace ink_kv8 {
INK_KV8_INLINE float scale(unsigned code) {
    return ldexpf(float(8 + (code & 7)), int(code >> 3) - 20);
}

INK_KV8_INLINE unsigned scale_code(float maximum) {
    // Metal chooses the smallest scale covering 126 steps. A bounded search
    // also handles values below the smallest scale without log2/cast overflow.
    unsigned low = 0, high = 255;
    while (low < high) {
        const unsigned mid = (low + high) / 2;
        if (scale(mid) * 126.0f < maximum) low = mid + 1;
        else high = mid;
    }
    return low;
}

INK_KV8_INLINE signed char quant(float value, float s, unsigned code, unsigned lane) {
    const int bit = lane < 8 ? int((code >> (7 - lane)) & 1) : 0;
    const float limit = lane < 8 && !bit ? 126.0f : 127.0f;
    const float y = fminf(fmaxf(value / s, -limit), limit);
    const float q = lane < 8 ? 2.0f * rintf((y - float(bit)) * 0.5f) + float(bit) : rintf(y);
    return static_cast<signed char>(fminf(fmaxf(q, -limit), limit));
}

INK_KV8_INLINE unsigned stored_code(const signed char *p) {
    unsigned code = 0;
    for (unsigned i = 0; i < 8; ++i) code = (code << 1) | (static_cast<unsigned char>(p[i]) & 1);
    return code;
}
}

#undef INK_KV8_INLINE
