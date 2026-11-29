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
// J.gain_off holds dg_off in A, J.forget_off holds df_off in A. Grid: (tokens, jobs, 1), block: 256.
INK_KERNEL(k_ctrl_post_norm) {
    const CtrlArgs a = arg<CtrlArgs>(packed_args);
    const uint tok = blockIdx.x, toff = tok * a.tstride;
    const CtrlJob J = a.job[blockIdx.y];
    const uint tid = threadIdx.x, sg = tid >> 5, lane = tid & 31;
    __shared__ float sh[32];
    float o[9];
    float ss = 0.0f;
#pragma unroll
    for (uint k = 0; k < 9; ++k) {
        const uint ch = tid + k * 256u;
        const float u = A[J.u_off + toff + ch];
        const float m = A[J.m_off + toff + ch];
        const float dg = A[J.gain_off + toff + ch];
        const float df = A[J.forget_off + toff + ch];
        const float v = u - tanhf(df) * u + tanhf(dg) * m;
        o[k] = v;
        ss += v * v;
    }
    const float r = rsqrtf(tg_sum(ss, sh, sg, lane, 8) / E + 1e-6f);
    const float *w = reinterpret_cast<const float *>(PB + J.norm_w);
#pragma unroll
    for (uint k = 0; k < 9; ++k) {
        const uint ch = tid + k * 256u;
        A[J.res_out + toff + ch] = rms_weighted(o[k], r, w[ch]);
    }
}
