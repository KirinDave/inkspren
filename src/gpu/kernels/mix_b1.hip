#include "decode_common.h"

struct MixJob { uint nS, nQ; uint s_off[6]; int q_off; uint out_off[4]; int norm_off[4]; float eps; uint tstride;
                int ncopy[4][3]; uint pad_t; int hcopy[4][3]; int hout[4]; uint hstride, nof32; };

static_assert(sizeof(MixJob) == 200);

INK_KERNEL(k_mix_b1_attn) {
    // jobs are packed contiguously in the ArgPack: one MixJob per grid.x block
    const MixJob J = arg<MixJob>(packed_args, blockIdx.x);
    const uint tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u;
    const uint toff = blockIdx.y * J.tstride;
    // 192 threads (6 waves), 3 float4s (12 channels) per thread -> matches k_mix reduction order bit-for-bit.
    __shared__ float part[6][32];
    __shared__ float red[32];
    __shared__ float sh2[6][4];
    __shared__ float coefficients[4][6];
    const uint nS = J.nS, nQ = J.nQ;
    float4 s[6][3];
    #pragma unroll
    for (uint i = 0; i < 6; i++) {
        if (i < nS) {
            const float4 *sp = reinterpret_cast<const float4 *>(A + J.s_off[i] + toff);
            s[i][0] = sp[tid];
            s[i][1] = sp[tid + 192u];
            s[i][2] = sp[tid + 384u];
        } else {
            s[i][0] = s[i][1] = s[i][2] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    auto dot4 = [](float4 a, float4 b) -> float {
        return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
    };
    float4 o[4][3];
    if (J.q_off < 0) {
        #pragma unroll
        for (int k = 0; k < 3; k++) {
            o[0][k] = s[0][k];
            o[1][k] = o[2][k] = o[3][k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    } else {
        const float4 *Q = reinterpret_cast<const float4 *>(PB + J.q_off);
        float4 qv[4][3];
        #pragma unroll
        for (uint q = 0; q < 4; q++) {
            if (q < nQ) {
                const float4 *qp = Q + q * (E / 4);
                qv[q][0] = qp[tid];
                qv[q][1] = qp[tid + 192u];
                qv[q][2] = qp[tid + 384u];
            } else {
                qv[q][0] = qv[q][1] = qv[q][2] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        // v index: i*5 + 0 -> ss_i ; i*5 + 1 + q -> dot_iq
        #pragma unroll
        for (uint i = 0; i < 6; i++) {
            if (i < nS) {
                float ss = dot4(s[i][0], s[i][0]) + dot4(s[i][1], s[i][1]) + dot4(s[i][2], s[i][2]);
                float d0 = dot4(s[i][0], qv[0][0]) + dot4(s[i][1], qv[0][1]) + dot4(s[i][2], qv[0][2]);
                float d1 = nQ > 1 ? (dot4(s[i][0], qv[1][0]) + dot4(s[i][1], qv[1][1]) + dot4(s[i][2], qv[1][2])) : 0.0f;
                float d2 = nQ > 2 ? (dot4(s[i][0], qv[2][0]) + dot4(s[i][1], qv[2][1]) + dot4(s[i][2], qv[2][2])) : 0.0f;
                float d3 = nQ > 3 ? (dot4(s[i][0], qv[3][0]) + dot4(s[i][1], qv[3][1]) + dot4(s[i][2], qv[3][2])) : 0.0f;
                ss = simd_sum(ss);
                d0 = simd_sum(d0);
                if (nQ > 1) d1 = simd_sum(d1);
                if (nQ > 2) d2 = simd_sum(d2);
                if (nQ > 3) d3 = simd_sum(d3);
                if (lane == 0) {
                    part[sg][i * 5 + 0] = ss;
                    part[sg][i * 5 + 1] = d0;
                    part[sg][i * 5 + 2] = d1;
                    part[sg][i * 5 + 3] = d2;
                    part[sg][i * 5 + 4] = d3;
                }
            } else if (lane == 0) {
                part[sg][i * 5 + 0] = 0.0f;
                part[sg][i * 5 + 1] = 0.0f;
                part[sg][i * 5 + 2] = 0.0f;
                part[sg][i * 5 + 3] = 0.0f;
                part[sg][i * 5 + 4] = 0.0f;
            }
        }
        __syncthreads();
        if (tid < 30) {
            red[tid] = part[0][tid] + part[1][tid] + part[2][tid] + part[3][tid] + part[4][tid] + part[5][tid];
        }
        __syncthreads();
        if (tid < 4) {
            const uint q = tid;
            float rr[6];
            #pragma unroll
            for (uint i = 0; i < 6; i++) rr[i] = rsqrtf(red[i * 5] / E + 1e-6f);
            float sc[6], mx = -INFINITY;
            #pragma unroll
            for (uint i = 0; i < 6; i++) {
                sc[i] = i < nS ? rr[i] * red[i * 5 + 1 + q] * (1.0f / 48.0f) : -INFINITY;
                mx = fmaxf(mx, sc[i]);
            }
            float den = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 6; i++) {
                sc[i] = i < nS ? expf(sc[i] - mx) : 0.0f;
                den += sc[i];
            }
            const float inv_den = 1.0f / den;
            #pragma unroll
            for (uint i = 0; i < 6; i++) coefficients[q][i] = sc[i] * inv_den * rr[i];
        }
        __syncthreads();
        #pragma unroll
        for (uint q = 0; q < 4; q++) {
            if (q >= nQ) {
                o[q][0] = o[q][1] = o[q][2] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                continue;
            }
            #pragma unroll
            for (int k = 0; k < 3; k++) {
                float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
                #pragma unroll
                for (uint i = 0; i < 6; i++) {
                    const float c = coefficients[q][i];
                    ax = fmaf(c, s[i][k].x, ax);
                    ay = fmaf(c, s[i][k].y, ay);
                    az = fmaf(c, s[i][k].z, az);
                    aw = fmaf(c, s[i][k].w, aw);
                }
                o[q][k] = make_float4(ax, ay, az, aw);
            }
        }
    }
    const uint nOut = J.q_off < 0 ? 1 : nQ;
    // optional RMSNorm per output: one reduction round for all outputs
    float ssq[4];
    #pragma unroll
    for (uint q = 0; q < 4; q++) {
        if (q < nOut) {
            const float t = dot4(o[q][0], o[q][0]) + dot4(o[q][1], o[q][1]) + dot4(o[q][2], o[q][2]);
            ssq[q] = simd_sum(t);
        } else {
            ssq[q] = 0.0f;
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int q = 0; q < 4; q++) sh2[sg][q] = ssq[q];
    }
    __syncthreads();
    #pragma unroll
    for (uint q = 0; q < 4; q++) {
        if (q >= nOut) break;
        const float t = sh2[0][q] + sh2[1][q] + sh2[2][q] + sh2[3][q] + sh2[4][q] + sh2[5][q];
        // plain RMSNorm copies (eps 1e-6, no weight) for the loop controllers' inputs
        const float rn = rsqrtf(t / E + 1e-6f);
        for (int c = 0; c < 3; c++) {
            if (J.ncopy[q][c] >= 0) {
                float4 *dp = reinterpret_cast<float4 *>(A + J.ncopy[q][c] + toff);
                #pragma unroll
                for (int k = 0; k < 3; k++) {
                    dp[tid + k * 192u] = make_float4(o[q][k].x * rn, o[q][k].y * rn, o[q][k].z * rn, o[q][k].w * rn);
                }
            }
        }
        float4 *outp = reinterpret_cast<float4 *>(A + J.out_off[q] + toff);
        if (J.norm_off[q] >= 0) {
            const float r = rsqrtf(t / E + J.eps);
            const float4 *wp = reinterpret_cast<const float4 *>(PB + J.norm_off[q]);
            #pragma unroll
            for (int k = 0; k < 3; k++) {
                const float4 wv = wp[tid + k * 192u];
                outp[tid + k * 192u] = make_float4(
                    o[q][k].x * r * wv.x, o[q][k].y * r * wv.y,
                    o[q][k].z * r * wv.z, o[q][k].w * r * wv.w);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 3; k++) outp[tid + k * 192u] = o[q][k];
        }
    }
}
