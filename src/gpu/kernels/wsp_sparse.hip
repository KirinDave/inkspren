#include "gpu_compat.h"

extern "C" __global__ __launch_bounds__(64) void k_wsp_sparse_amp(
    const float *arena,
    const float *act,
    const uint32_t *experts,
    const uint32_t *channels,
    const float *coeffs,
    float *amp_out,
    uint32_t *stats_counts,
    float *stats_amps,
    uint32_t first,
    uint32_t routes_off,
    int32_t stride,
    uint32_t layer_idx,
    uint32_t rectified,
    float alpha,
    float tau
) {
    const uint32_t i = blockIdx.x;
    const uint32_t j = threadIdx.x;
    const uint32_t t = first + i;
    const float *routes = arena + int64_t(routes_off) + int64_t(t) * int64_t(stride);
    const float *act_tok = act + size_t(t) * 8u * 1152u;
    const uint32_t exp_j = experts[j];
    const uint32_t ch_j = channels[j];

    float val = 0.0f;
    #pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) {
        const float r_id = routes[k];
        if (r_id >= 0.0f && r_id < 128.0f && uint32_t(r_id) == exp_j) {
            val = coeffs[j] * act_tok[k * 1152u + ch_j] * routes[8u + k];
        }
    }

    __shared__ float partial[64];
    partial[j] = val;
    __syncthreads();
    for (uint32_t s = 32u; s > 0u; s >>= 1u) {
        if (j < s) {
            partial[j] += partial[j + s];
        }
        __syncthreads();
    }

    if (j == 0u) {
        const float s_t = partial[0];
        const float eff = rectified ? fmaxf(0.0f, s_t - tau) : s_t;
        const float a = isfinite(eff) ? (alpha * eff) : 0.0f;
        amp_out[i] = a;
        atomicAdd(stats_counts + layer_idx * 2u, 1u);
        if (a != 0.0f) {
            atomicAdd(stats_counts + layer_idx * 2u + 1u, 1u);
            atomicAdd(stats_amps + layer_idx, fabsf(a));
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void k_wsp_sparse_sub(
    float *arena,
    const float *amp,
    const float *dir,
    uint32_t first,
    uint32_t y_off,
    int32_t stride
) {
    const uint32_t i = blockIdx.y;
    const float a = amp[i];
    if (a == 0.0f) {
        return;
    }
    const uint32_t col = blockIdx.x * 128u + threadIdx.x;
    const uint32_t t = first + i;
    const int64_t idx = int64_t(y_off) + int64_t(t) * int64_t(stride) + int64_t(col);
    arena[idx] -= a * dir[col];
}

static __device__ __forceinline__ float sparse_excitation(
    const float *routes, const float *act_tok, const uint32_t *experts,
    const uint32_t *channels, const float *coeffs, float tau, float *partial
) {
    const uint32_t j = threadIdx.x;
    const uint32_t exp_j = experts[j];
    const uint32_t ch_j = channels[j];

    float val = 0.0f;
    #pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) {
        const float r_id = routes[k];
        if (r_id >= 0.0f && r_id < 128.0f && uint32_t(r_id) == exp_j) {
            val = coeffs[j] * act_tok[k * 1152u + ch_j] * routes[8u + k];
        }
    }

    partial[j] = val;
    __syncthreads();
    for (uint32_t s = 32u; s > 0u; s >>= 1u) {
        if (j < s) {
            partial[j] += partial[j + s];
        }
        __syncthreads();
    }

    const float score = partial[0];
    return isfinite(score) ? fmaxf(0.0f, score - tau) : 0.0f;
}

static __device__ __forceinline__ float sensor_ema(float previous, float exc, float decay) {
    return decay * previous + (1.0f - decay) * exc;
}

extern "C" __global__ __launch_bounds__(64) void k_implant_sparse_sensor(
    const float *arena,
    const float *act_buf,
    const uint32_t *experts,
    const uint32_t *channels,
    const float *coeffs,
    float *signal_values,
    uint32_t *sensor_triggers,
    uint32_t routes_off,
    uint32_t act_off,
    uint32_t signal_slot,
    uint32_t trigger_slot,
    float tau,
    float decay
) {
    __shared__ float partial[64];
    const float exc = sparse_excitation(
        arena + size_t(routes_off), act_buf + size_t(act_off), experts, channels, coeffs, tau, partial);
    if (threadIdx.x == 0u) {
        signal_values[signal_slot] = sensor_ema(signal_values[signal_slot], exc, decay);
        if (exc > 0.0f) {
            atomicAdd(sensor_triggers + trigger_slot, 1u);
        }
    }
}

// Receipt layout: safe rows, then (EMA bits, trigger count, excitation bits) per evaluated row.
// Once the gate crosses, the current head as well as every following head may be wrong.
extern "C" __global__ __launch_bounds__(64) void k_implant_sparse_probe_w4(
    const float *arena, const float *act_buf, const uint32_t *experts,
    const uint32_t *channels, const float *coeffs,
    const float *signal_values, const uint32_t *sensor_triggers, uint32_t *trial,
    uint32_t routes_off, int32_t stride, uint32_t signal_slot, uint32_t trigger_slot,
    uint32_t width, float tau, float decay, float gate_gt
) {
    __shared__ float partial[64];
    __shared__ uint32_t safe;
    float ema = signal_values[signal_slot];
    uint32_t triggers = sensor_triggers[trigger_slot];
    if (threadIdx.x == 0u) {
        safe = 0u;
        trial[0] = 0u;
    }
    __syncthreads();
    if (!(ema <= gate_gt)) {
        if (threadIdx.x == 0u) trial[0] = UINT32_MAX;
        return;
    }
    #pragma unroll
    for (uint32_t row = 0; row < 4u; ++row) {
        if (row >= width) break;
        const int64_t routes = int64_t(routes_off) + int64_t(row) * int64_t(stride);
        const float exc = sparse_excitation(
            arena + routes, act_buf + size_t(row) * 8u * 1152u,
            experts, channels, coeffs, tau, partial);
        if (threadIdx.x == 0u) {
            ema = sensor_ema(ema, exc, decay);
            triggers += uint32_t(exc > 0.0f);
            trial[1u + 3u * row] = __float_as_uint(ema);
            trial[2u + 3u * row] = triggers;
            trial[3u + 3u * row] = __float_as_uint(exc);
            if (ema <= gate_gt) trial[0] = ++safe;
        }
        __syncthreads();
        if (safe != row + 1u) break;
    }
}

extern "C" __global__ void k_implant_sparse_publish_w4(
    const uint32_t *trial, float *signal_values, uint32_t *sensor_triggers,
    uint32_t signal_slot, uint32_t trigger_slot, uint32_t keep
) {
    signal_values[signal_slot] = __uint_as_float(trial[3u * keep - 2u]);
    sensor_triggers[trigger_slot] = trial[3u * keep - 1u];
}

extern "C" __global__ __launch_bounds__(128) void k_implant_attn_scale(
    float *arena,
    const float *head_scales,
    const float *signal_values,
    uint32_t *actuator_fires,
    uint32_t layer,
    uint32_t base_off,
    uint32_t row_stride,
    uint32_t use_signal_gate,
    uint32_t signal_slot,
    uint32_t fire_slot,
    float gate_gt
) {
    if (use_signal_gate && signal_values[signal_slot] <= gate_gt) {
        return;
    }
    const uint32_t h = blockIdx.x;
    const float s = head_scales[layer * 24u + h];
    if (s == 1.0f) {
        return;
    }
    const uint32_t row = blockIdx.y;
    const uint32_t d = threadIdx.x;
    const size_t idx =
        size_t(base_off) + size_t(row) * size_t(row_stride) + size_t(h) * 128u + size_t(d);
    arena[idx] *= s;
    if (d == 0u && row == 0u) {
        atomicAdd(actuator_fires + fire_slot, 1u);
    }
}
