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

// Shared scaling body for the stock and speculative attention actuators.
// count_enabled (last) gates the fire-counter write; speculative calls pass 0.
static __device__ __forceinline__ void attn_scale_apply(
    float *arena, const float *head_scales, uint32_t *actuator_fires, uint32_t fire_slot,
    uint32_t layer, uint32_t base_off, uint32_t row_stride, uint32_t count_enabled
) {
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
    if (count_enabled != 0u && d == 0u && row == 0u) {
        atomicAdd(actuator_fires + fire_slot, 1u);
    }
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
    attn_scale_apply(arena, head_scales, actuator_fires, fire_slot, layer, base_off, row_stride, 1u);
}

// Speculative twin of k_implant_attn_scale: identical scaling arithmetic, no signal
// gate, no counter writes.
extern "C" __global__ __launch_bounds__(128) void k_implant_attn_scale_trial(
    float *arena,
    const float *head_scales,
    uint32_t layer,
    uint32_t base_off,
    uint32_t row_stride
) {
    attn_scale_apply(arena, head_scales, nullptr, 0u, layer, base_off, row_stride, 0u);
}

// One trial op, exactly 4 little-endian u32 words (kind, slot, index, value).
//   kind 0: sensor update - slot = signal slot, index = (trigger_slot << 16) | sensor_index,
//                           value = decay bits.
//   kind 1: gate read     - slot = signal slot, value = threshold bits; cuts the trial on
//                           the first !(ema <= threshold), the scalar gate predicate.
//   kind 2: counter add   - slot = fire slot, value = integer addend.
struct TrialOp {
    uint32_t kind;
    uint32_t slot;
    uint32_t index;
    uint32_t value;
};

// Grid: (width, 1, 1), TG: 64. Row = blockIdx.x; act rows use the grouped GU stride
// 8*1152; the excitation for (sensor_index, row) lands at excitations[sensor_index*4 + row].
extern "C" __global__ __launch_bounds__(64) void k_implant_sparse_excitation(
    const float *arena,
    const float *act_buf,
    const uint32_t *experts,
    const uint32_t *channels,
    const float *coeffs,
    float *excitations,
    uint32_t routes_off,
    int32_t stride,
    uint32_t sensor_index,
    float tau
) {
    __shared__ float partial[64];
    const uint32_t row = blockIdx.x;
    const int64_t routes = int64_t(routes_off) + int64_t(row) * int64_t(stride);
    const float exc = sparse_excitation(
        arena + routes, act_buf + size_t(row) * 8u * 1152u, experts, channels, coeffs, tau,
        partial);
    if (threadIdx.x == 0u) {
        excitations[sensor_index * 8u + row] = exc;
    }
}

// Grid: (1, 1, 1), TG: 1. Snapshots are chronological rows of three 64-slot planes:
// [ema bits x64][trigger x64][fire x64] (192 u32 per row). Row 0 initializes from live,
// row r from row r-1; a crossing row keeps the state its prefix operations produced
// (committed rows are strictly earlier). Live buffers are never written. cutoff is the
// number of leading committed rows, 0..width (0 when the first row is gated).
extern "C" __global__ void k_implant_fold_trial(
    const TrialOp *ops,
    const float *excitations,
    const float *live_ema,
    const uint32_t *live_triggers,
    const uint32_t *live_fires,
    uint32_t *snapshots,
    uint32_t *cutoff,
    uint32_t nops,
    uint32_t width
) {
    for (uint32_t i = 0u; i < 64u; ++i) {
        snapshots[i] = __float_as_uint(live_ema[i]);
        snapshots[64u + i] = live_triggers[i];
        snapshots[128u + i] = live_fires[i];
    }
    uint32_t r = 0u;
    for (; r < width; ++r) {
        const uint32_t base = r * 192u;
        if (r != 0u) {
            for (uint32_t i = 0u; i < 192u; ++i) {
                snapshots[base + i] = snapshots[base - 192u + i];
            }
        }
        bool cut = false;
        for (uint32_t o = 0u; o < nops; ++o) {
            const TrialOp op = ops[o];
            if (op.kind == 0u) {
                const float exc = excitations[(op.index & 0xFFFFu) * 8u + r];
                const float prev = __uint_as_float(snapshots[base + op.slot]);
                snapshots[base + op.slot] =
                    __float_as_uint(sensor_ema(prev, exc, __uint_as_float(op.value)));
                snapshots[base + 64u + (op.index >> 16)] += uint32_t(exc > 0.0f);
            } else if (op.kind == 1u) {
                const float ema = __uint_as_float(snapshots[base + op.slot]);
                if (!(ema <= __uint_as_float(op.value))) {
                    cut = true;
                    break;
                }
            } else {
                snapshots[base + 128u + op.slot] += op.value;
            }
        }
        if (cut) {
            break;
        }
    }
    cutoff[0] = r;
}

// Grid: (1, 1, 1), TG: 64. Publishes accepted row keep-1 across the whole bus;
// keep 0 accepts nothing and writes no live state.
extern "C" __global__ __launch_bounds__(64) void k_implant_publish_trial(
    const uint32_t *snapshots,
    float *ema,
    uint32_t *triggers,
    uint32_t *fires,
    uint32_t keep
) {
    const uint32_t i = threadIdx.x;
    if (keep == 0u) {
        return;
    }
    const uint32_t base = (keep - 1u) * 192u;
    ema[i] = __uint_as_float(snapshots[base + i]);
    triggers[i] = snapshots[base + 64u + i];
    fires[i] = snapshots[base + 128u + i];
}

// Speculative twin of k_wsp_sparse_amp: identical amplitude arithmetic, no
// diagnostic atomics. The trial amp lands in the sidecar staging buffer and is
// folded into per-row snapshot planes by k_implant_writer_fold_trial.
extern "C" __global__ __launch_bounds__(64) void k_wsp_sparse_amp_trial(
    const float *arena,
    const float *act,
    const uint32_t *experts,
    const uint32_t *channels,
    const float *coeffs,
    float *amp_out,
    uint32_t first,
    uint32_t routes_off,
    int32_t stride,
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
        amp_out[i] = isfinite(eff) ? (alpha * eff) : 0.0f;
    }
}

struct WriterVisitOp {
    uint32_t staged_base;
    uint32_t layer_idx;
};

// Grid: (1, 1, 1), TG: 1. Snapshots are WIDTH chronological rows of six words:
// [eval, trig] per layer table, then amp bits per layer table. Row 0 starts from
// the live diagnostic pair; each committed row (r < cutoff) folds its ops in
// visit order, matching sequential decode accumulation (row r's layer-16 visit
// precedes row r's layer-17 visit, rows advance together). Staged rows are keyed
// (slot * nwriters + writer) * WIDTH + row, so revisits across passes never
// overwrite. Rows at or past cutoff contribute nothing.
extern "C" __global__ void k_implant_writer_fold_trial(
    const WriterVisitOp *ops,
    const float *staged,
    const uint32_t *live_counts,
    const float *live_amps,
    uint32_t *snapshots,
    const uint32_t *cutoff,
    uint32_t nops,
    uint32_t use_cutoff,
    uint32_t width
) {
    uint32_t counts[4];
    float amps[2];
    for (uint32_t i = 0u; i < 4u; ++i) {
        counts[i] = live_counts[i];
    }
    for (uint32_t i = 0u; i < 2u; ++i) {
        amps[i] = live_amps[i];
    }
    const uint32_t cut = use_cutoff ? min(cutoff[0], width) : width;
    for (uint32_t r = 0u; r < width; ++r) {
        if (r < cut) {
            for (uint32_t o = 0u; o < nops; ++o) {
                const WriterVisitOp op = ops[o];
                const float a = staged[op.staged_base + r];
                const uint32_t layer = op.layer_idx;
                counts[layer * 2u] += 1u;
                if (a != 0.0f) {
                    counts[layer * 2u + 1u] += 1u;
                    amps[layer] += fabsf(a);
                }
            }
        }
        for (uint32_t i = 0u; i < 4u; ++i) {
            snapshots[r * 6u + i] = counts[i];
        }
        for (uint32_t i = 0u; i < 2u; ++i) {
            snapshots[r * 6u + 4u + i] = __float_as_uint(amps[i]);
        }
    }
}

// Grid: (1, 1, 1), TG: 8. Publishes accepted row keep-1 across the writer
// planes; keep 0 accepts nothing and writes no live state.
extern "C" __global__ void k_implant_writer_publish_trial(
    const uint32_t *snapshots,
    uint32_t *live_counts,
    float *live_amps,
    uint32_t keep
) {
    const uint32_t i = threadIdx.x;
    if (keep == 0u || i >= 6u) {
        return;
    }
    const uint32_t v = snapshots[(keep - 1u) * 6u + i];
    if (i < 4u) {
        live_counts[i] = v;
    } else {
        live_amps[i - 4u] = __uint_as_float(v);
    }
}
