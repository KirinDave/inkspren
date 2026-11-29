// Derived from Nib's repack_iq.hip (Apache-2.0); only Q4_K and Q5_K retained.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace inkling {
namespace {

static constexpr uint32_t GGML_T_Q4_K   = 12;
static constexpr uint32_t GGML_T_Q5_K   = 13;

[[noreturn]] void repack_iq_fail(const char * msg) {
    std::fprintf(stderr, "[repack_iq] CONTRACT VIOLATION: %s\n", msg);
    std::abort();
}

__device__ __forceinline__ float load_f16_unaligned(const uint8_t * p) {
    const uint16_t bits = (uint16_t) p[0] | ((uint16_t) p[1] << 8);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
}

// Quantize 32 floats held one-per-lane across a Wave32 warp into one SoA Q8_0 block.
__device__ __forceinline__ void warp_quant_q8_32(
    float val, int8_t * dst_qs, __half * dst_d, size_t blk_idx, int lane) {
    const float amax = warp_max_f32(fabsf(val));
    const float d    = amax * (1.0f / 127.0f);
    const float invd = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(val * invd);
    if (q >  127) q =  127;
    if (q < -127) q = -127;
    dst_qs[blk_idx * 32 + lane] = (int8_t) q;
    if (lane == 0) {
        dst_d[blk_idx] = __float2half(d);
    }
}

// ---------------------------------------------------------------------------
// 2. Dense Q4_K -> SoaQ8Matrix (1 warp = 1 QK_K=256 super-block = 8 Q8 blocks)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void get_scale_min_k4_dev(int j, const uint8_t * q, uint8_t & sc, uint8_t & m) {
    if (j < 4) {
        sc = q[j] & 63u;
        m  = q[j + 4] & 63u;
    } else {
        sc = (uint8_t) ((q[j + 4] & 0xfu) | ((q[j - 4] >> 6) << 4));
        m  = (uint8_t) ((q[j + 4] >>  4)  | ((q[j - 0] >> 6) << 4));
    }
}

__global__ void __launch_bounds__(256)
repack_q4_k_to_soa_q8_kernel(const uint8_t * __restrict__ raw,
                             int8_t * __restrict__ d_qs, __half * __restrict__ d_d,
                             int rows, int K, int dst_row_offset) {
    // block_q4_K = 144 B: d(2), dmin(2), scales(12), qs(128)
    const int nb_super = K >> 8;
    const int nb_q8    = K >> 5;
    const size_t total_super = (size_t) rows * nb_super;
    const size_t sb = ((size_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane  = threadIdx.x & 31;
    if (sb >= total_super) return;

    const int r = (int) (sb / nb_super);
    const int s = (int) (sb - (size_t) r * nb_super);
    const uint8_t * blk = raw + sb * 144;
    const float d    = load_f16_unaligned(blk + 0);
    const float dmin = load_f16_unaligned(blk + 2);
    const uint8_t * scales = blk + 4;
    const uint8_t * qs     = blk + 16;
    const size_t dst_blk0  = (size_t) (dst_row_offset + r) * nb_q8 + (size_t) s * 8;

#pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4_dev(2 * g + 0, scales, sc1, m1);
        get_scale_min_k4_dev(2 * g + 1, scales, sc2, m2);
        const uint8_t qb = qs[g * 32 + lane];
        const float v0 = (d * (float) sc1) * (float) (qb & 0xfu) - (dmin * (float) m1);
        const float v1 = (d * (float) sc2) * (float) (qb >>  4)  - (dmin * (float) m2);
        warp_quant_q8_32(v0, d_qs, d_d, dst_blk0 + 2 * g + 0, lane);
        warp_quant_q8_32(v1, d_qs, d_d, dst_blk0 + 2 * g + 1, lane);
    }
}

// ---------------------------------------------------------------------------
// 3. Dense Q5_K -> SoaQ8Matrix (1 warp = 1 QK_K=256 super-block = 8 Q8 blocks)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
repack_q5_k_to_soa_q8_kernel(const uint8_t * __restrict__ raw,
                             int8_t * __restrict__ d_qs, __half * __restrict__ d_d,
                             int rows, int K, int dst_row_offset) {
    // block_q5_K = 176 B: d(2), dmin(2), scales(12), qh(32), qs(128)
    const int nb_super = K >> 8;
    const int nb_q8    = K >> 5;
    const size_t total_super = (size_t) rows * nb_super;
    const size_t sb = ((size_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane  = threadIdx.x & 31;
    if (sb >= total_super) return;

    const int r = (int) (sb / nb_super);
    const int s = (int) (sb - (size_t) r * nb_super);
    const uint8_t * blk = raw + sb * 176;
    const float d    = load_f16_unaligned(blk + 0);
    const float dmin = load_f16_unaligned(blk + 2);
    const uint8_t * scales = blk + 4;
    const uint8_t   qh_b   = blk[16 + lane];
    const uint8_t * qs     = blk + 48;
    const size_t dst_blk0  = (size_t) (dst_row_offset + r) * nb_q8 + (size_t) s * 8;

#pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4_dev(2 * g + 0, scales, sc1, m1);
        get_scale_min_k4_dev(2 * g + 1, scales, sc2, m2);
        const uint8_t qb = qs[g * 32 + lane];
        const uint8_t u1 = (uint8_t) (1u << (2 * g));
        const uint8_t u2 = (uint8_t) (2u << (2 * g));
        const float v0 = (d * (float) sc1) * (float) ((qb & 0xfu) + ((qh_b & u1) ? 16u : 0u)) - (dmin * (float) m1);
        const float v1 = (d * (float) sc2) * (float) ((qb >>  4)  + ((qh_b & u2) ? 16u : 0u)) - (dmin * (float) m2);
        warp_quant_q8_32(v0, d_qs, d_d, dst_blk0 + 2 * g + 0, lane);
        warp_quant_q8_32(v1, d_qs, d_d, dst_blk0 + 2 * g + 1, lane);
    }
}


} // namespace

namespace detail {
void repack_dense_to_soa_q8(uint32_t type, const void *raw, int8_t *qs, __half *d,
                            int rows, int k, int offset, hipStream_t stream) {
    constexpr int threads = 256;
    const auto *input = static_cast<const uint8_t *>(raw);
    const size_t warps = size_t(rows) * (k / 256);
    const auto grid = (warps * 32 + threads - 1) / threads;
    switch (type) {
    case GGML_T_Q4_K:
        repack_q4_k_to_soa_q8_kernel<<<grid, threads, 0, stream>>>(input, qs, d, rows, k, offset);
        break;
    case GGML_T_Q5_K:
        repack_q5_k_to_soa_q8_kernel<<<grid, threads, 0, stream>>>(input, qs, d, rows, k, offset);
        break;
    default:
        repack_iq_fail("unsupported draft operand type");
    }
}
} // namespace detail
} // namespace inkling
