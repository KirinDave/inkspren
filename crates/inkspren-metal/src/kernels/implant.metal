// ================================ Unified Runtime Model Implant & SignalBus Kernels ================================
// Included after persona.metal in Engine::load_with.
// Mirrors src/gpu/kernels/wsp_sparse.hip (`k_implant_sparse_sensor` & `k_implant_attn_scale`)
// so ROCm, CUDA, and Metal execute identical SignalBus-gated runtime implants.

struct ImplantSensorArgs {
    uint routes_off;
    uint act_off;
    uint signal_slot;
    uint trigger_slot;
    float tau;
    float decay;
    uint pad0;
    uint pad1;
};

// Grid: (1, 1, 1), TG: 64 (WSP_K).
// Computes sparse expert-channel sensor score over `ar.act` + `sel`, updates named SignalBus EMA slot.
kernel void k_implant_sparse_sensor(
    device const float * A [[buffer(2)]],
    constant ImplantSensorArgs & a [[buffer(5)]],
    device const uint * experts [[buffer(8)]],
    device const uint * channels [[buffer(9)]],
    device const float * coeffs [[buffer(10)]],
    device float * bus_values [[buffer(11)]],
    device uint * sensor_triggers [[buffer(12)]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sdata[64];
    float val = 0.0f;
    if (tid < 64u) {
        const uint e = experts[tid];
        const uint ch = channels[tid];
        const float coeff = coeffs[tid];
        device const float * routes = A + a.routes_off;
        for (uint j = 0u; j < TOPK; j++) {
            const float rid = routes[j];
            if (rid >= 0.0f && uint(rid) == e) {
                const float rw = routes[TOPK + j];
                const float h = A[a.act_off + j * FF + ch];
                val = coeff * (rw * h);
                break;
            }
        }
    }
    sdata[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        const float score = sdata[0];
        const float excess = max(0.0f, score - a.tau);
        const float prev = bus_values[a.signal_slot];
        bus_values[a.signal_slot] = a.decay * prev + excess;
        if (excess > 0.0f) {
            sensor_triggers[a.trigger_slot] += 1u;
        }
    }
}

struct ImplantAttnArgs {
    uint layer;
    uint base_off;
    uint row_stride;
    uint use_gate;
    uint signal_slot;
    uint fire_slot;
    uint is_half;
    uint pad0;
    float gate_gt;
    uint pad1;
    uint pad2;
    uint pad3;
};

// Grid: (NH, tokens, 1), TG: HD (128).
// Scales per-head attention output (`ar.attn_g` f32 or `b.agh`/`d.agh` f16) before `wo`,
// optionally gated by a SignalBus value (`bus_values[signal_slot] > gate_gt`).
kernel void k_implant_attn_scale(
    device float * A [[buffer(2)]],
    constant ImplantAttnArgs & a [[buffer(5)]],
    device const float * head_scales [[buffer(8)]],
    device const float * bus_values [[buffer(9)]],
    device atomic_uint * actuator_fires [[buffer(10)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint head = tgp.x;
    const uint tok = tgp.y;
    if (head >= NH || tid >= HD) return;
    if (a.use_gate != 0u && !(bus_values[a.signal_slot] > a.gate_gt)) {
        return;
    }
    const float scale = head_scales[a.layer * NH + head];
    if (scale == 1.0f) {
        return;
    }
    if (a.is_half != 0u) {
        device half * ptr = (device half *) (A + a.base_off);
        const ulong idx = (ulong) tok * (ulong) a.row_stride + (ulong) (head * HD + tid);
        ptr[idx] = half(float(ptr[idx]) * scale);
    } else {
        const ulong idx = (ulong) a.base_off + (ulong) tok * (ulong) a.row_stride + (ulong) (head * HD + tid);
        A[idx] *= scale;
    }
    if (tid == 0u) {
        atomic_fetch_add_explicit(&actuator_fires[a.fire_slot], 1u, memory_order_relaxed);
    }
}
