#pragma once

constexpr uint V8_PLANE = NKV * HD;
constexpr uint V8_ROW_BYTES = 3 * V8_PLANE + 2 * NKV;

__device__ __forceinline__ const uchar *v8_row(const half *page, uint row) {
    return reinterpret_cast<const uchar *>(page) + size_t(row) * V8_ROW_BYTES;
}

__device__ __forceinline__ float v8_scale(const uchar *row, uint group) {
    return __half2float(reinterpret_cast<const half *>(row + 3 * V8_PLANE)[group]);
}
