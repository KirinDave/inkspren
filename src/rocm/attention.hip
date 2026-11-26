// Inkling 2 Mini (inkling2_loop) decode attention for ROCm/HIP: k_attn and k_attn_combine from
// kernels.metal, fp16 K/V cache only.
//
// A layer's key range is reduced to split-K partials by one k_attn dispatch; the partial softmax
// combine and the output gate are always a second dispatch, so no workgroup waits on another one. The
// Metal kernel's fused "last split combines and gates" branch (pad == 0, the atomic last_tg counter) is
// not ported: the baseline sets pad = 1 and dispatches k_attn_combine.
//
// ABI (decode_common.h): buffers W, PB, A, KV, CS, toks and an ArgPack. W and toks are unused. ArgPack
// index 0 carries the dispatch's argument struct, as engine.rs passes one struct per dispatch.
//
// k_attn: grid (nsplit, NKV), 128 threads (4 waves of 32). Workgroup (sp, g) owns key split sp of kv
// head g and serves q heads 3g..3g+2: K/V short conv with its state update, K clip, V RMSNorm, Q clip,
// R clip, log-scale tau, relative-position bias, per-head sink and a partial online softmax, written
// to A[part_off ..]. The split whose range ends at pos also computes and stores this token's K/V.
// k_attn_combine: grid (NH), 128 threads. Merges a head's split partials plus the zero-logit sink and
// applies the sigmoid output gate.
//
// HIP notes:
//  * Shared arrays read as float4 are 16-byte aligned and every such index is a multiple of 4 floats.
//    K/V rows are half at HD strides, so the 8-byte vector loads stay aligned; PB tables are 256-byte
//    aligned, which keeps the relative-bias float4 loads 16-byte aligned.
//  * This token's K/V is read back only through shared memory (kc / vc), and only by the workgroup
//    whose key range ends at pos, the one that computed and stored it: a non-owner's range stops short
//    of pos, so it never touches that row. A plain global store is not ordered against another
//    workgroup's load on HIP, and nothing here asks it to be.
//  * The owner's store lands in slot KVIDX(pos) while the other splits read slots for the keys in
//    [pos + 1 - nkeys, pos). Those are all distinct from KVIDX(pos) exactly when cap >= nkeys, which
//    the host guarantees by growing the cache to at least the key count (swa cap >= min(pos + 1, EXT),
//    full cap >= pos + 1). A smaller ring would let the current token's store overwrite values another
//    split is still reading, with no in-kernel way to observe the ordering.
#include "decode_common.h"

// mirrors engine.rs AttnArgs: 34 32-bit fields
struct alignas(4) AttnArgs {
    uint pos, nkeys, first_pos, ring, cap, k_base, v_base, cs_off;
    uint q_off, k_off, v_off, r_off, sink_off; int kdyn_off, vdyn_off; uint part_off;
    uint kconv_w, vconv_w, qclip_w, relclip_w, relbias_w; float tau; uint kps, nsplit;
    uint ctr, gate_off, out_off, pad;      // ctr and pad belong to the dropped fused combine
    uint sp0, noown, gstr, istr, idx0; float lastbias;
};
static_assert(sizeof(AttnArgs) == 136);

// mirrors engine.rs CombineArgs
struct alignas(4) CombineArgs { uint part_off, nsplit, gate_off, out_off; };
static_assert(sizeof(CombineArgs) == 16);

// row (g, idx) of the bound K/V cache, and the slot a position lives in
#define KVROW(g, idx) ((g) * a.gstr + (idx) * a.istr)
#define KVIDX(p) (a.ring ? ((p) % a.cap) : ((p) - a.idx0))

// HIP has no half4; two half2s give the same 8-byte load
struct alignas(8) hv4 { half2 lo, hi; };
static_assert(sizeof(hv4) == 8);
__device__ __forceinline__ float4 to_f4(hv4 h) {
    const float2 lo = __half22float2(h.lo), hi = __half22float2(h.hi);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}
__device__ __forceinline__ float4 scale4(float4 v, float s) {
    return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
}
__device__ __forceinline__ float4 fma4(float4 a, float s, float4 b) {
    return make_float4(a.x + s * b.x, a.y + s * b.y, a.z + s * b.z, a.w + s * b.w);
}

INK_KERNEL(k_attn) {
    const AttnArgs a = arg<AttnArgs>(packed_args);
    const uint tid = threadIdx.x, sg = tid >> 5, lane = tid & 31;
    const uint sp = blockIdx.x, g = blockIdx.y;

    __shared__ __align__(16) float4 qs4[3][HD / 4];
    __shared__ __align__(16) float rs[3][NREL];
    __shared__ __align__(16) float kc[HD], vc[HD];
    __shared__ float red[4][8];
    __shared__ float ms_[4][3], ls_[4][3];
    __shared__ __align__(16) float4 os_[4][3][32];

    const uint j0 = sp * a.kps, j1 = min(a.nkeys, j0 + a.kps);
    const bool owns = (j1 == a.nkeys) && a.noown == 0;
    const float *qclip = (const float *) (PB + a.qclip_w);

    // ---- phase 1: raw values + partial norms
    float q[3];
    for (int h = 0; h < 3; h++) { const uint H = g * 3 + h; q[h] = A[a.q_off + H * HD + tid] * qclip[H * HD + tid]; }
    float kx = 0.0f, vx = 0.0f;
    if (owns) {
        const uint c = g * HD + tid;
        const float scl = a.kdyn_off >= 0 ? (1.0f / 3.0f) : 0.4472135954999579f;
        for (int which = 0; which < 2; which++) {
            const uint ch = which * (NKV * HD) + c;
            const float *w = (const float *) (PB + (which == 0 ? a.kconv_w : a.vconv_w)) + c * 4;
            float *hh = CS + a.cs_off + ch * 3;
            const float x = A[(which == 0 ? a.k_off : a.v_off) + c], h0 = hh[0], h1 = hh[1], h2 = hh[2];
            float acc = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x;
            const int dyn = which == 0 ? a.kdyn_off : a.vdyn_off;
            if (dyn >= 0) { const float *t = A + dyn + g * 4; acc += t[0] * x + t[1] * h2 + t[2] * h1 + t[3] * h0; }
            hh[0] = h1; hh[1] = h2; hh[2] = x;
            if (which == 0) kx = (x + acc) * scl; else vx = (x + acc) * scl;
        }
    }
    float r = 0.0f;
    if (tid < 48) {
        const uint h = tid / 16, i = tid % 16, H = g * 3 + h;
        r = A[a.r_off + H * NREL + i] * ((const float *) (PB + a.relclip_w))[H * NREL + i];
    }
    // a head's 16 relative-bias lanes fill one half-wave, so a 16-lane xor tree norms each head on its own
    float rn = r * r;
    rn += simd_shuffle_xor(rn, 1); rn += simd_shuffle_xor(rn, 2); rn += simd_shuffle_xor(rn, 4); rn += simd_shuffle_xor(rn, 8);
    {
        const float s0 = simd_sum(q[0] * q[0]), s1 = simd_sum(q[1] * q[1]), s2 = simd_sum(q[2] * q[2]);
        const float s3 = simd_sum(kx * kx), s4 = simd_sum(vx * vx);
        const float s5 = simd_max(fabsf(kx)), s6 = simd_max(fabsf(vx));
        if (lane == 0) { red[sg][0] = s0; red[sg][1] = s1; red[sg][2] = s2; red[sg][3] = s3; red[sg][4] = s4; red[sg][5] = s5; red[sg][6] = s6; }
    }
    __syncthreads();
    float tot[5];
    for (int i = 0; i < 5; i++) tot[i] = red[0][i] + red[1][i] + red[2][i] + red[3][i];
    // logit = (q.k)/sqrt(HD) + r.B[d] - sink  (bias + sink are unscaled, as llama.cpp folds them into the mask)
    for (int h = 0; h < 3; h++) {
        const float f = clamp(QK_CLIP / (sqrtf(tot[h]) + 1e-6f), 0.0f, 1.0f) * a.tau * 0.08838834764831845f;
        reinterpret_cast<float *>(qs4[h])[tid] = q[h] * f;
    }
    if (tid < 48) rs[tid / 16][tid % 16] = r * clamp(REL_CLIP / (sqrtf(rn) + 1e-6f), 0.0f, 1.0f) * a.tau;
    if (owns) {
        const float kf = clamp(QK_CLIP / (sqrtf(tot[3]) + 1e-6f), 0.0f, 1.0f), vf = rsqrtf(tot[4] / (float) HD + 1e-6f);
        const float k = kx * kf, v = vx * vf;
        const uint idx = KVIDX(a.pos);
        kc[tid] = k; vc[tid] = v;
        KV[a.k_base + KVROW(g, idx) + tid] = __float2half_rn(k);
        KV[a.v_base + KVROW(g, idx) + tid] = __float2half_rn(v);
    }
    float sink[3];
    for (int h = 0; h < 3; h++) sink[h] = A[a.sink_off + g * 3 + h];
    __syncthreads();
    const float *relb = (const float *) (PB + a.relbias_w);

    // ---- barrier-free per-wave online softmax over 8-key blocks (4 lanes per key for the scores)
    const uint kk = lane / 4, pp = lane % 4;
    float m[3] = {-INFINITY, -INFINITY, -INFINITY}, l[3] = {0.0f, 0.0f, 0.0f};
    float4 o[3];
    for (int h = 0; h < 3; h++) o[h] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 rl[3];
    for (int h = 0; h < 3; h++) rl[h] = *reinterpret_cast<const float4 *>(&rs[h][pp * 4]);
    for (uint jb = j0 + sg * 8; jb < j1; jb += 32) {
        const uint j = jb + kk;
        const bool valid = j < j1;
        const uint p = a.first_pos + min(j, j1 - 1);
        const uint idx = KVIDX(p);
        float acc[3] = {0.0f, 0.0f, 0.0f};
        if (p == a.pos) {
            for (int c = 0; c < 8; c++) {
                const float4 kf = *reinterpret_cast<const float4 *>(&kc[pp * 32 + c * 4]);
                for (int h = 0; h < 3; h++) acc[h] += dot(qs4[h][pp * 8 + c], kf);
            }
        } else {
            const hv4 *kr = reinterpret_cast<const hv4 *>(KV + a.k_base + KVROW(g, idx) + pp * 32);
            for (int c = 0; c < 8; c++) {
                const float4 kf = to_f4(kr[c]);
                for (int h = 0; h < 3; h++) acc[h] += dot(qs4[h][pp * 8 + c], kf);
            }
        }
        const uint d = a.pos - p;
        if (d < EXT) {
            const float4 bb = *reinterpret_cast<const float4 *>(relb + d * NREL + pp * 4);
            for (int h = 0; h < 3; h++) acc[h] += dot(rl[h], bb);
        }
        if (a.lastbias != 0.0f && j == a.nkeys - 1) for (int h = 0; h < 3; h++) acc[h] += a.lastbias * 0.25f;
        float pr[3], sc_[3];
        for (int h = 0; h < 3; h++) {
            float t = acc[h];
            t += simd_shuffle_xor(t, 1); t += simd_shuffle_xor(t, 2);
            t = valid ? t - sink[h] : -INFINITY;
            const float mx = max(m[h], simd_max(t));
            sc_[h] = expf(m[h] - mx);
            pr[h] = expf(t - mx);
            l[h] = l[h] * sc_[h] + simd_sum(pr[h]) * 0.25f;
            m[h] = mx;
            o[h] = scale4(o[h], sc_[h]);
        }
        // V: lane owns dims [4*lane, 4*lane+4); 8 keys of this block
        for (uint ks = 0; ks < 8; ks++) {
            const uint jq = jb + ks;
            if (jq >= j1) break;                    // true in every lane
            const uint pq = a.first_pos + jq;
            const uint iq = KVIDX(pq);
            const float4 v = (pq == a.pos)
                ? *reinterpret_cast<const float4 *>(&vc[lane * 4])
                : to_f4(*reinterpret_cast<const hv4 *>(KV + a.v_base + KVROW(g, iq) + lane * 4));
            for (int h = 0; h < 3; h++) o[h] = fma4(o[h], simd_shuffle(pr[h], (int) (ks * 4)), v);
        }
    }
    // ---- merge the 4 waves' partial softmax states
    if (lane == 0) for (int h = 0; h < 3; h++) { ms_[sg][h] = m[h]; ls_[sg][h] = l[h]; }
    for (int h = 0; h < 3; h++) os_[sg][h][lane] = o[h];
    __syncthreads();
    for (int h = 0; h < 3; h++) {
        float M = -INFINITY;
        for (int s2 = 0; s2 < 4; s2++) M = max(M, ms_[s2][h]);
        float L = 0.0f, O = 0.0f;
        for (int s2 = 0; s2 < 4; s2++) {
            const float w = ms_[s2][h] == -INFINITY ? 0.0f : expf(ms_[s2][h] - M);
            L += w * ls_[s2][h];
            O += w * reinterpret_cast<const float *>(os_[s2][h])[tid];
        }
        float *P = A + a.part_off + ((g * 3 + h) * a.nsplit + a.sp0 + sp) * (HD + 2);
        if (tid == 0) { P[0] = M; P[1] = L; }
        P[2 + tid] = O;
    }
}

// merge split partials (+ zero-logit sink) and apply the sigmoid output gate. grid: NH workgroups x 128 threads
INK_KERNEL(k_attn_combine) {
    const CombineArgs a = arg<CombineArgs>(packed_args);
    const uint h = blockIdx.x, tid = threadIdx.x;
    const float *P = A + a.part_off + h * a.nsplit * (HD + 2);
    float M = 0.0f;  // sink logit
    for (uint s = 0; s < a.nsplit; s++) M = max(M, P[s * (HD + 2)]);
    float L = expf(-M), o = 0.0f;
    for (uint s = 0; s < a.nsplit; s++) {
        const float w = expf(P[s * (HD + 2)] - M);
        L += w * P[s * (HD + 2) + 1];
        o += w * P[s * (HD + 2) + 2 + tid];
    }
    const uint i = h * HD + tid;
    A[a.out_off + i] = o / L * sigm(A[a.gate_off + i]);
}

#undef KVROW
#undef KVIDX
