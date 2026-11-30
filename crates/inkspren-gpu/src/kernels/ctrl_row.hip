#include "controller_common.h"

__device__ __forceinline__ void ctrl_g(const float *down, uint p, float (&g)[8]) {
    for (int i = 0; i < 8; i++) g[i] = down[p * 8 + i];
}

__device__ __forceinline__ float ctrl_lane(const uchar *PB, const float *A, const CtrlJob &J,
                                            uint toff, uint ch, uint p, const float (&g)[8]) {
    float dg = ctrl_q8_dot8(PB + J.gain_off, ch, p, g);
    float df = ctrl_q8_dot8(PB + J.forget_off, ch, p, g);
    dg += simd_shuffle_xor(dg, 1); dg += simd_shuffle_xor(dg, 2); dg += simd_shuffle_xor(dg, 4);
    df += simd_shuffle_xor(df, 1); df += simd_shuffle_xor(df, 2); df += simd_shuffle_xor(df, 4);
    float o = 0;
    if (p == 0) {
        const float u = A[J.u_off + toff + ch], m = A[J.m_off + toff + ch];
        o = u - tanhf(df) * u + tanhf(dg) * m;
    }
    return o;
}

// One CTA owns the full (token, controller) row; only its final F32 values leave LDS.
__device__ __forceinline__ void ctrl_row(const uchar *PB, float *A, const CtrlArgs &a,
                                        float *raw, float *partials, float &gain) {
    constexpr uint tiles = E / 32;
    const uint tok = blockIdx.x, toff = tok * a.tstride;
    const CtrlJob J = a.job[blockIdx.y];
    const uint tid = threadIdx.x, lane = tid % 32, p = lane % 8;
    float g[8];
    ctrl_g(A + J.out_off + toff, p, g);
    for (uint ch = tid / 8; ch < E; ch += blockDim.x / 8) {
        const float value = ctrl_lane(PB, A, J, toff, ch, p, g);
        if (p == 0) raw[ch] = value;
    }
    __syncthreads();

    // The old CTA reduced each four-channel wave (xor 2,1), then its eight wave
    // sums (xor 4,2,1). Permuting the channels reproduces that tree in one wave.
    // Additional terms in the old shuffle tree were only +0 (these are squares).
    const uint column = (lane >> 3) | ((lane & 7) << 2);
    for (uint tile = tid / 32; tile < tiles; tile += blockDim.x / 32) {
        const float v = raw[tile * 32 + column];
        const float ss = simd_sum(v * v);
        if (lane == 0) {
            partials[tile] = ss;
        }
    }
    __syncthreads();
    if (tid == 0) gain = rms_gain(partials, tiles, 1e-6f);
    __syncthreads();

    const float *w = reinterpret_cast<const float *>(PB + J.norm_w);
    for (uint i = tid; i < E; i += blockDim.x) {
        A[J.res_out + toff + i] = rms_weighted(raw[i], gain, w[i]);
    }
}

INK_KERNEL(k_ctrl_norm_row) {
    __shared__ float raw[E], partials[E / 32], gain;
    ctrl_row(PB, A, arg<CtrlArgs>(packed_args), raw, partials, gain);
}

// Prefill controller post + RMSNorm after MvQ8Wmma has already projected dg/df into arena scratch:
// J.gain_off holds dg_off in A, J.forget_off holds df_off in A. Grid: (tokens, jobs, 1), block: 192.
// 192 threads (6 waves), 3 float4s (12 channels) per thread -> 192 * 12 = 2304 = E.
INK_KERNEL(k_ctrl_post_norm) {
    const CtrlArgs a = arg<CtrlArgs>(packed_args);
    const uint tok = blockIdx.x, toff = tok * a.tstride;
    const CtrlJob J = a.job[blockIdx.y];
    const uint tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u;
    __shared__ float sh[6];
    const float4 *__restrict__ up  = reinterpret_cast<const float4 *>(A + J.u_off + toff);
    const float4 *__restrict__ mp  = reinterpret_cast<const float4 *>(A + J.m_off + toff);
    const float4 *__restrict__ dgp = reinterpret_cast<const float4 *>(A + J.gain_off + toff);
    const float4 *__restrict__ dfp = reinterpret_cast<const float4 *>(A + J.forget_off + toff);
    float ss = 0.0f;
    auto eval = [&](uint idx) -> float4 {
        const float4 u  = up[idx];
        const float4 m  = mp[idx];
        const float4 dg = dgp[idx];
        const float4 df = dfp[idx];
        const float vx = u.x - tanhf(df.x) * u.x + tanhf(dg.x) * m.x;
        const float vy = u.y - tanhf(df.y) * u.y + tanhf(dg.y) * m.y;
        const float vz = u.z - tanhf(df.z) * u.z + tanhf(dg.z) * m.z;
        const float vw = u.w - tanhf(df.w) * u.w + tanhf(dg.w) * m.w;
        ss += vx * vx + vy * vy + vz * vz + vw * vw;
        return make_float4(vx, vy, vz, vw);
    };
    const float4 o0 = eval(tid);
    const float4 o1 = eval(tid + 192u);
    const float4 o2 = eval(tid + 384u);
    ss = simd_sum(ss);
    if (lane == 0) sh[sg] = ss;
    __syncthreads();
    const float total = sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5];
    const float r = rsqrtf(total / E + 1e-6f);
    const float4 *__restrict__ wp = reinterpret_cast<const float4 *>(PB + J.norm_w);
    float4 *__restrict__ outp = reinterpret_cast<float4 *>(A + J.res_out + toff);
    auto store = [&](uint idx, float4 o) {
        const float4 w = wp[idx];
        outp[idx] = make_float4(
            rms_weighted(o.x, r, w.x),
            rms_weighted(o.y, r, w.y),
            rms_weighted(o.z, r, w.z),
            rms_weighted(o.w, r, w.w));
    };
    store(tid, o0);
    store(tid + 192u, o1);
    store(tid + 384u, o2);
}
