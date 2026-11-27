#include "controller_common.h"

INK_KERNEL(k_ctrl_norm_b1) {
    const CtrlArgs a = arg<CtrlArgs>(packed_args);
    const uint tg = blockIdx.x, tok = blockIdx.z, toff = tok * a.tstride;
    const uint tid = threadIdx.x, sg = threadIdx.x / 32, lane = threadIdx.x % 32;
    __shared__ float sh[32];
    __shared__ bool last;
    const CtrlJob J = a.job[blockIdx.y];
    const uint ch = tg * 32 + sg * 4 + lane / 8;
    const uint p = lane % 8;
    float g[8];
    for (int i = 0; i < 8; i++) g[i] = A[J.out_off + toff + p * 8 + i];
    ushort4 ga = *(const ushort4 *) (PB + J.gain_off + ch * 128 + p * 16);
    ushort4 gb = *(const ushort4 *) (PB + J.gain_off + ch * 128 + p * 16 + 8);
    ushort4 fa = *(const ushort4 *) (PB + J.forget_off + ch * 128 + p * 16);
    ushort4 fb = *(const ushort4 *) (PB + J.forget_off + ch * 128 + p * 16 + 8);
    float dg = bf16f(ga.x) * g[0] + bf16f(ga.y) * g[1] + bf16f(ga.z) * g[2] + bf16f(ga.w) * g[3] +
               bf16f(gb.x) * g[4] + bf16f(gb.y) * g[5] + bf16f(gb.z) * g[6] + bf16f(gb.w) * g[7];
    float df = bf16f(fa.x) * g[0] + bf16f(fa.y) * g[1] + bf16f(fa.z) * g[2] + bf16f(fa.w) * g[3] +
               bf16f(fb.x) * g[4] + bf16f(fb.y) * g[5] + bf16f(fb.z) * g[6] + bf16f(fb.w) * g[7];
    dg += simd_shuffle_xor(dg, 1); dg += simd_shuffle_xor(dg, 2); dg += simd_shuffle_xor(dg, 4);
    df += simd_shuffle_xor(df, 1); df += simd_shuffle_xor(df, 2); df += simd_shuffle_xor(df, 4);
    float o = 0;
    if (p == 0) {
        const float u = A[J.u_off + toff + ch], m = A[J.m_off + toff + ch];
        o = u - tanhf(df) * u + tanhf(dg) * m;
        A[J.res_out + toff + ch] = o;
    }
    const float ss = tg_sum(o * o, sh, sg, lane, 8);
    if (tid == 0) A[J.ss_off + toff + tg] = ss;
    static_assert(E / 32 < 127);
    auto *counter = reinterpret_cast<uint *>(A + J.ss_off + 127);
    // Raw rows and per-CTA partials must be globally published before arrival.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint prior = __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        last = prior == E / 32 - 1;
    }
    __syncthreads();
    if (!last) return;
    // This CTA is the last arrival. Each consumer explicitly acquires the chain.
    (void) __hip_atomic_load(counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    const float r = rms_gain(A + J.ss_off, E / 32, 1e-6f);
    const float *w = reinterpret_cast<const float *>(PB + J.norm_w);
    for (uint i = tid; i < E; i += 256) {
        A[J.res_out + i] = rms_weighted(A[J.res_out + i], r, w[i]);
    }
    __syncthreads();
    if (tid == 0) __hip_atomic_store(counter, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
