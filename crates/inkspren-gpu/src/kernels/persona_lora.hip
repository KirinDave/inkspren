#include "gpu_compat.h"

// Portable HIP/CUDA Dual-Persona LoRA kernels (matching src/persona.metal).
// Supports live blending of two FP16 LoRA adapters (ad0, ad1) with scales (scale0, scale1)
// across both single-token decode (tokens == 1) and batched prefill (tokens > 1).

extern "C" __global__ __launch_bounds__(128) void k_plora_lin_a(
    const float *arena,
    const uint8_t *ad0,
    const uint8_t *ad1,
    float *tmp,
    uint32_t x_base_off,
    uint32_t x_row_stride,
    uint32_t a0_off,
    uint32_t a1_off,
    uint32_t in_dim,
    uint32_t r0,
    uint32_t r1,
    float scale0,
    float scale1
) {
    const uint32_t row = blockIdx.x;
    const uint32_t slot = blockIdx.y; // 0..r0 -> ad0, 16..16+r1 -> ad1
    const uint32_t tid = threadIdx.x;

    const bool is1 = slot >= 16u;
    const uint32_t r = is1 ? (slot - 16u) : slot;
    const uint32_t rank = is1 ? r1 : r0;
    const uint32_t a_off = is1 ? a1_off : a0_off;
    const float scale = is1 ? scale1 : scale0;
    if (r >= rank || a_off == 0xFFFFFFFFu || scale == 0.0f) {
        if (tid == 0u) {
            tmp[size_t(row) * 32u + slot] = 0.0f;
        }
        return;
    }

    const float *x = arena + size_t(x_base_off) + size_t(row) * size_t(x_row_stride);
    const half *a_row = reinterpret_cast<const half *>((is1 ? ad1 : ad0) + size_t(a_off)) + size_t(r) * size_t(in_dim);

    float acc = 0.0f;
    for (uint32_t k = tid; k < in_dim; k += 128u) {
        acc += x[k] * __half2float(a_row[k]);
    }

    __shared__ float partial[128];
    partial[tid] = acc;
    __syncthreads();
    for (uint32_t s = 64u; s > 0u; s >>= 1u) {
        if (tid < s) {
            partial[tid] += partial[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        tmp[size_t(row) * 32u + slot] = partial[0] * scale;
    }
}

extern "C" __global__ __launch_bounds__(128) void k_plora_lin_b(
    float *arena,
    const uint8_t *ad0,
    const uint8_t *ad1,
    const float *tmp,
    uint32_t *fire_counter,
    uint32_t y_base_off,
    uint32_t y_row_stride,
    uint32_t b0_off,
    uint32_t b1_off,
    uint32_t out_dim,
    uint32_t r0,
    uint32_t r1,
    float scale0,
    float scale1,
    uint32_t fire_slot
) {
    const uint32_t o = blockIdx.x * 128u + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (o >= out_dim) {
        return;
    }

    const float *trow = tmp + size_t(row) * 32u;
    float delta = 0.0f;
    if (r0 > 0u && b0_off != 0xFFFFFFFFu && scale0 != 0.0f) {
        const half *b0 = reinterpret_cast<const half *>(ad0 + size_t(b0_off)) + size_t(o) * size_t(r0);
        for (uint32_t r = 0u; r < r0; ++r) {
            delta += __half2float(b0[r]) * trow[r];
        }
    }
    if (r1 > 0u && b1_off != 0xFFFFFFFFu && scale1 != 0.0f) {
        const half *b1 = reinterpret_cast<const half *>(ad1 + size_t(b1_off)) + size_t(o) * size_t(r1);
        for (uint32_t r = 0u; r < r1; ++r) {
            delta += __half2float(b1[r]) * trow[16u + r];
        }
    }
    if (delta != 0.0f) {
        arena[size_t(y_base_off) + size_t(row) * size_t(y_row_stride) + size_t(o)] += delta;
    }
    if (o == 0u && row == 0u) {
        atomicAdd(fire_counter + fire_slot, 1u);
    }
}

// Trial twin of k_plora_lin_b: identical arithmetic, no fire-counter writes, so a
// speculative trial never touches the live bus. Accepted-row telemetry is folded
// from the transaction program instead.
extern "C" __global__ __launch_bounds__(128) void k_plora_lin_b_trial(
    float *arena,
    const uint8_t *ad0,
    const uint8_t *ad1,
    const float *tmp,
    uint32_t y_base_off,
    uint32_t y_row_stride,
    uint32_t b0_off,
    uint32_t b1_off,
    uint32_t out_dim,
    uint32_t r0,
    uint32_t r1,
    float scale0,
    float scale1
) {
    const uint32_t o = blockIdx.x * 128u + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (o >= out_dim) {
        return;
    }

    const float *trow = tmp + size_t(row) * 32u;
    float delta = 0.0f;
    if (r0 > 0u && b0_off != 0xFFFFFFFFu && scale0 != 0.0f) {
        const half *b0 = reinterpret_cast<const half *>(ad0 + size_t(b0_off)) + size_t(o) * size_t(r0);
        for (uint32_t r = 0u; r < r0; ++r) {
            delta += __half2float(b0[r]) * trow[r];
        }
    }
    if (r1 > 0u && b1_off != 0xFFFFFFFFu && scale1 != 0.0f) {
        const half *b1 = reinterpret_cast<const half *>(ad1 + size_t(b1_off)) + size_t(o) * size_t(r1);
        for (uint32_t r = 0u; r < r1; ++r) {
            delta += __half2float(b1[r]) * trow[16u + r];
        }
    }
    if (delta != 0.0f) {
        arena[size_t(y_base_off) + size_t(row) * size_t(y_row_stride) + size_t(o)] += delta;
    }
}

// Single-token routed 128-expert MoE down LoRA (a2 -> b2 weighted by route weight).
extern "C" __global__ __launch_bounds__(128) void k_plora_moe_a2(
    const float *arena,
    const float *act_buf,
    const uint8_t *ad0,
    const uint8_t *ad1,
    float *tmp_moe,
    uint32_t routes_off,
    uint32_t act_off,
    uint32_t a2_0_off,
    uint32_t a2_1_off,
    uint32_t a2_0_exp_bytes,
    uint32_t a2_1_exp_bytes,
    uint32_t r0,
    uint32_t r1,
    float scale0,
    float scale1
) {
    const uint32_t k_idx = blockIdx.x; // 0..7 active routed expert
    const uint32_t slot = blockIdx.y;  // 0..r0 -> ad0, 8..8+r1 -> ad1
    const uint32_t tid = threadIdx.x;

    const bool is1 = slot >= 8u;
    const uint32_t r = is1 ? (slot - 8u) : slot;
    const uint32_t rank = is1 ? r1 : r0;
    const uint32_t base_off = is1 ? a2_1_off : a2_0_off;
    const uint32_t exp_bytes = is1 ? a2_1_exp_bytes : a2_0_exp_bytes;
    const float scale = is1 ? scale1 : scale0;

    const float *routes = arena + size_t(routes_off);
    const float r_id = routes[k_idx];
    const float r_w = routes[8u + k_idx];
    if (r >= rank || base_off == 0xFFFFFFFFu || scale == 0.0f || r_id < 0.0f || r_id >= 128.0f) {
        if (tid == 0u) {
            tmp_moe[k_idx * 16u + slot] = 0.0f;
        }
        return;
    }

    const uint32_t exp = uint32_t(r_id);
    const float *act_k = act_buf + size_t(act_off) + size_t(k_idx) * 1152u;
    const half *a_row = reinterpret_cast<const half *>(
        (is1 ? ad1 : ad0) + size_t(base_off) + size_t(exp) * size_t(exp_bytes)
    ) + size_t(r) * 1152u;

    float acc = 0.0f;
    for (uint32_t c = tid; c < 1152u; c += 128u) {
        acc += act_k[c] * __half2float(a_row[c]);
    }
    __shared__ float partial[128];
    partial[tid] = acc;
    __syncthreads();
    for (uint32_t s = 64u; s > 0u; s >>= 1u) {
        if (tid < s) {
            partial[tid] += partial[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        tmp_moe[k_idx * 16u + slot] = partial[0] * r_w * scale;
    }
}

extern "C" __global__ __launch_bounds__(128) void k_plora_moe_b2(
    float *arena,
    const uint8_t *ad0,
    const uint8_t *ad1,
    const float *tmp_moe,
    uint32_t *fire_counter,
    uint32_t routes_off,
    uint32_t y_off,
    uint32_t b2_0_off,
    uint32_t b2_1_off,
    uint32_t b2_0_exp_bytes,
    uint32_t b2_1_exp_bytes,
    uint32_t r0,
    uint32_t r1,
    float scale0,
    float scale1,
    uint32_t fire_slot
) {
    const uint32_t o = blockIdx.x * 128u + threadIdx.x;
    if (o >= 2304u) {
        return;
    }
    const float *routes = arena + size_t(routes_off);
    float delta = 0.0f;
    for (uint32_t k_idx = 0u; k_idx < 8u; ++k_idx) {
        const float r_id = routes[k_idx];
        if (r_id < 0.0f || r_id >= 128.0f) {
            continue;
        }
        const uint32_t exp = uint32_t(r_id);
        const float *tk = tmp_moe + k_idx * 16u;
        if (r0 > 0u && b2_0_off != 0xFFFFFFFFu && scale0 != 0.0f) {
            const half *b0 = reinterpret_cast<const half *>(
                ad0 + size_t(b2_0_off) + size_t(exp) * size_t(b2_0_exp_bytes)
            ) + size_t(o) * size_t(r0);
            for (uint32_t r = 0u; r < r0; ++r) {
                delta += __half2float(b0[r]) * tk[r];
            }
        }
        if (r1 > 0u && b2_1_off != 0xFFFFFFFFu && scale1 != 0.0f) {
            const half *b1 = reinterpret_cast<const half *>(
                ad1 + size_t(b2_1_off) + size_t(exp) * size_t(b2_1_exp_bytes)
            ) + size_t(o) * size_t(r1);
            for (uint32_t r = 0u; r < r1; ++r) {
                delta += __half2float(b1[r]) * tk[8u + r];
            }
        }
    }
    if (delta != 0.0f) {
        arena[size_t(y_off) + size_t(o)] += delta;
    }
    if (o == 0u) {
        atomicAdd(fire_counter + fire_slot, 1u);
    }
}

// Grouped trial twin of k_plora_moe_a2: one launch covers every trial row. Routes
// and the accumulated row follow the traversal's signed arena stride (physical rows
// run reverse-chronological); activations use the grouped GU assignment order
// (token-major, 8 slots per token). tmp_moe is indexed [token][k_idx][16]. No fire
// counter: the trial transaction counts accepted rows.
extern "C" __global__ __launch_bounds__(128) void k_plora_moe_a2_g(
    const float *arena,
    const float *act_buf,
    const uint8_t *ad0,
    const uint8_t *ad1,
    float *tmp_moe,
    uint32_t routes_off,
    int32_t routes_stride,
    uint32_t a2_0_off,
    uint32_t a2_1_off,
    uint32_t a2_0_exp_bytes,
    uint32_t a2_1_exp_bytes,
    uint32_t r0,
    uint32_t r1,
    float scale0,
    float scale1
) {
    const uint32_t k_idx = blockIdx.x; // 0..7 active routed expert
    const uint32_t slot = blockIdx.y;  // 0..r0 -> ad0, 8..8+r1 -> ad1
    const uint32_t token = blockIdx.z;
    const uint32_t tid = threadIdx.x;

    const bool is1 = slot >= 8u;
    const uint32_t r = is1 ? (slot - 8u) : slot;
    const uint32_t rank = is1 ? r1 : r0;
    const uint32_t base_off = is1 ? a2_1_off : a2_0_off;
    const uint32_t exp_bytes = is1 ? a2_1_exp_bytes : a2_0_exp_bytes;
    const float scale = is1 ? scale1 : scale0;

    const float *routes = arena + size_t(routes_off) + int64_t(token) * int64_t(routes_stride);
    const float r_id = routes[k_idx];
    const float r_w = routes[8u + k_idx];
    if (r >= rank || base_off == 0xFFFFFFFFu || scale == 0.0f || r_id < 0.0f || r_id >= 128.0f) {
        if (tid == 0u) {
            tmp_moe[(size_t(token) * 8u + k_idx) * 16u + slot] = 0.0f;
        }
        return;
    }

    const uint32_t exp = uint32_t(r_id);
    const float *act_k = act_buf + (size_t(token) * 8u + k_idx) * 1152u;
    const half *a_row = reinterpret_cast<const half *>(
        (is1 ? ad1 : ad0) + size_t(base_off) + size_t(exp) * size_t(exp_bytes)
    ) + size_t(r) * 1152u;

    float acc = 0.0f;
    for (uint32_t c = tid; c < 1152u; c += 128u) {
        acc += act_k[c] * __half2float(a_row[c]);
    }
    __shared__ float partial[128];
    partial[tid] = acc;
    __syncthreads();
    for (uint32_t s = 64u; s > 0u; s >>= 1u) {
        if (tid < s) {
            partial[tid] += partial[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        tmp_moe[(size_t(token) * 8u + k_idx) * 16u + slot] = partial[0] * r_w * scale;
    }
}

// Grouped trial twin of k_plora_moe_b2: applies the routed down LoRA delta to every
// trial row's y row between the native reduce and the post convolution. No fire
// counter; accepted rows are counted by the trial transaction.
extern "C" __global__ __launch_bounds__(128) void k_plora_moe_b2_g(
    float *arena,
    const uint8_t *ad0,
    const uint8_t *ad1,
    const float *tmp_moe,
    uint32_t routes_off,
    int32_t routes_stride,
    uint32_t y_off,
    uint32_t b2_0_off,
    uint32_t b2_1_off,
    uint32_t b2_0_exp_bytes,
    uint32_t b2_1_exp_bytes,
    uint32_t r0,
    uint32_t r1,
    float scale0,
    float scale1
) {
    const uint32_t o = blockIdx.x * 128u + threadIdx.x;
    const uint32_t token = blockIdx.y;
    if (o >= 2304u) {
        return;
    }
    const float *routes = arena + size_t(routes_off) + int64_t(token) * int64_t(routes_stride);
    float delta = 0.0f;
    for (uint32_t k_idx = 0u; k_idx < 8u; ++k_idx) {
        const float r_id = routes[k_idx];
        if (r_id < 0.0f || r_id >= 128.0f) {
            continue;
        }
        const uint32_t exp = uint32_t(r_id);
        const float *tk = tmp_moe + (size_t(token) * 8u + k_idx) * 16u;
        if (r0 > 0u && b2_0_off != 0xFFFFFFFFu && scale0 != 0.0f) {
            const half *b0 = reinterpret_cast<const half *>(
                ad0 + size_t(b2_0_off) + size_t(exp) * size_t(b2_0_exp_bytes)
            ) + size_t(o) * size_t(r0);
            for (uint32_t r = 0u; r < r0; ++r) {
                delta += __half2float(b0[r]) * tk[r];
            }
        }
        if (r1 > 0u && b2_1_off != 0xFFFFFFFFu && scale1 != 0.0f) {
            const half *b1 = reinterpret_cast<const half *>(
                ad1 + size_t(b2_1_off) + size_t(exp) * size_t(b2_1_exp_bytes)
            ) + size_t(o) * size_t(r1);
            for (uint32_t r = 0u; r < r1; ++r) {
                delta += __half2float(b1[r]) * tk[8u + r];
            }
        }
    }
    if (delta != 0.0f) {
        arena[size_t(int64_t(y_off) + int64_t(token) * int64_t(routes_stride)) + size_t(o)] += delta;
    }
}


__device__ __forceinline__ float plora_bf16f(uint16_t b) {
    uint32_t u = uint32_t(b) << 16u;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t plora_f32_to_bf16(float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t r = u + (0x7FFFu + ((u >> 16u) & 1u));
    return uint16_t(r >> 16u);
}

// Merge dual linear LoRA into a BF16 parameter matrix in `pb_live` (router & loop controllers).
// Each thread owns one element, so the matrix is read and written in place and whatever other
// implants already put into that row is kept.
// Grid: (in_dim.div_ceil(256), out_dim, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void k_plora_merge_pb(
    uint8_t *pb_live,
    const uint8_t *ad0,
    const uint8_t *ad1,
    uint32_t pb_off,
    uint32_t a0_off,
    uint32_t b0_off,
    uint32_t a1_off,
    uint32_t b1_off,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t r0,
    uint32_t r1,
    float scale0,
    float scale1
) {
    __shared__ float b0_sh[16];
    __shared__ float b1_sh[16];

    const uint32_t o = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (o >= out_dim) return;

    const bool use0 = (scale0 != 0.0f) && (r0 > 0u) && (a0_off != 0xFFFFFFFFu) && (b0_off != 0xFFFFFFFFu);
    const bool use1 = (scale1 != 0.0f) && (r1 > 0u) && (a1_off != 0xFFFFFFFFu) && (b1_off != 0xFFFFFFFFu);
    if (use0 && tid < r0) {
        const half *b0 = reinterpret_cast<const half *>(ad0 + size_t(b0_off)) + size_t(o) * size_t(r0);
        b0_sh[tid] = __half2float(b0[tid]);
    }
    if (use1 && tid < r1) {
        const half *b1 = reinterpret_cast<const half *>(ad1 + size_t(b1_off)) + size_t(o) * size_t(r1);
        b1_sh[tid] = __half2float(b1[tid]);
    }
    __syncthreads();

    const uint32_t k = blockIdx.x * 256u + tid;
    if (k >= in_dim) return;

    const uint32_t lane = tid & 31u;
    const uint32_t nb_row = in_dim >> 5;
    const uint32_t blk_idx = k >> 5;
    uint8_t *blk = pb_live + size_t(pb_off) + (size_t(o) * size_t(nb_row) + size_t(blk_idx)) * 34u;
    half d_old;
    memcpy(&d_old, blk, sizeof(half));
    const int8_t q_old = static_cast<int8_t>(blk[2u + lane]);
    float v = __half2float(d_old) * float(q_old);
    if (use0) {
        const half *a0 = reinterpret_cast<const half *>(ad0 + size_t(a0_off));
        float d = 0.0f;
        for (uint32_t r = 0u; r < r0; ++r) {
            d += b0_sh[r] * __half2float(a0[size_t(r) * size_t(in_dim) + size_t(k)]);
        }
        v += d * scale0;
    }
    if (use1) {
        const half *a1 = reinterpret_cast<const half *>(ad1 + size_t(a1_off));
        float d = 0.0f;
        for (uint32_t r = 0u; r < r1; ++r) {
            d += b1_sh[r] * __half2float(a1[size_t(r) * size_t(in_dim) + size_t(k)]);
        }
        v += d * scale1;
    }
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, ink_shfl_xor32(amax, off));
    }
    const float d_new_f = amax / 127.0f;
    const half d_new = __float2half_rn(d_new_f);
    const float inv_d = d_new_f != 0.0f ? (1.0f / __half2float(d_new)) : 0.0f;
    const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
    if (lane == 0u) {
        memcpy(blk, &d_new, sizeof(half));
    }
    blk[2u + lane] = static_cast<uint8_t>(static_cast<int8_t>(qi));
}
