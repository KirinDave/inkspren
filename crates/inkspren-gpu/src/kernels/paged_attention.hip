#include "paged_attention.h"
#include "paged_v8.h"
#include "verifier_prefix.h"
#ifdef INK_KV8
#include "kv8_device.h"
#endif

namespace {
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

// Load and advance the original raw-projection convolution taps. A grouped
// workgroup keeps these taps in registers for its head until the final row.
struct ConvTaps {
    float h0, h1, h2;

    __device__ __forceinline__ static ConvTaps load(const float *p) {
        return {p[0], p[1], p[2]};
    }
    __device__ __forceinline__ void store(float *p) const {
        p[0] = h0; p[1] = h1; p[2] = h2;
    }
    __device__ __forceinline__ float advance(float x, const float *w, const float *dyn) {
        float acc = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x;
        if (dyn) acc += dyn[0] * x + dyn[1] * h2 + dyn[2] * h1 + dyn[3] * h0;
        h0 = h1; h1 = h2; h2 = x;
        return acc;
    }
};

__device__ __forceinline__ float conv_kv(
    const float *A, const uchar *PB, uint off, uint weight, int dyn,
    uint g, uint c, float scale, ConvTaps &taps
) {
    const float x = A[off + c];
    const float acc = taps.advance(x, reinterpret_cast<const float *>(PB + weight) + c * 4,
                                  dyn >= 0 ? A + dyn + g * 4 : nullptr);
    return (x + acc) * scale;
}

__device__ __forceinline__ float sum_waves(const float red[4][8], uint i) {
    return red[0][i] + red[1][i] + red[2][i] + red[3][i];
}

__device__ __forceinline__ void reduce_kv(float kx, float vx, float red[4][8], uint sg, uint lane) {
    const float k2 = simd_sum(kx * kx), v2 = simd_sum(vx * vx);
    if (lane == 0) { red[sg][3] = k2; red[sg][4] = v2; }
}

__device__ __forceinline__ float2 normalize_kv(float kx, float vx, const float red[4][8]) {
    const float kf = clamp(QK_CLIP / (sqrtf(sum_waves(red, 3)) + 1e-6f), 0.0f, 1.0f);
    const float vf = rsqrtf(sum_waves(red, 4) / (float) HD + 1e-6f);
    return make_float2(kx * kf, vx * vf);
}

// One block per KV head advances raw taps oldest-first. The consumed projection
// pair becomes that query's FP32 current row; pack rounds it after attention.
//
// Prefix is the journal a direct W4 trial rewinds from: row 0's convolution INPUT
// is recorded for every channel in the caller's row-0 buffer (the layout
// k_commit_conv_prefix reads), and the taps are journalled once the trial has kept
// prefix.keep rows. Rows at or past keep never enter the KV8 staging plane; the
// FP16 arm writes only the arena, and the caller's pack pass publishes the kept
// prefix alone. prefix.keep stays 0 for an ordinary dispatch, which journals
// nothing and advances the taps in place exactly as before.
template<bool Prefix = false>
__device__ __forceinline__ void kv_prepare(
    const PagedArgs &chunk, const uchar *PB, float *A, float *CS
#ifdef INK_KV8
    , half *KV
#endif
    , VerifierPrefix prefix = {}
) {
    const AttnArgs &a = chunk.attn;
    const uint tid = threadIdx.x, g = blockIdx.x, c = g * HD + tid;
    const uint sg = tid >> 5, lane = tid & 31;
    float *kh = CS + a.cs_off + c * 3, *vh = kh + NKV * HD * 3;
    ConvTaps kt = ConvTaps::load(kh), vt = ConvTaps::load(vh);
    __shared__ float red[4][8];
    for (uint row = 0; row < chunk.tokens; ++row) {
        float *arena = chunk.arena(A, row);
        constexpr float scale = 1.0f / 3.0f;
        const float kx = conv_kv(arena, PB, a.k_off, a.kconv_w, a.kdyn_off, g, c, scale, kt);
        const float vx = conv_kv(arena, PB, a.v_off, a.vconv_w, a.vdyn_off, g, c, scale, vt);
        if constexpr (Prefix) {
            if (prefix && row + 3u < chunk.tokens) {
                prefix.record(a.cs_off / 3 + c, row, kt.h2);
                prefix.record(a.cs_off / 3 + NKV * HD + c, row, vt.h2);
            }
            if (row + 1 == prefix.keep) { kt.store(kh); vt.store(vh); }
        }
        reduce_kv(kx, vx, red, sg, lane);
        __syncthreads();
        const auto [k, v] = normalize_kv(kx, vx, red);
#ifdef INK_KV8
        if (!Prefix || !prefix.keep || row < prefix.keep) {
            half *out = KV + size_t(row) * (2 * NKV * a.istr);
            const auto stored = ink_kv8::store(out + g * a.istr, out + (NKV + g) * a.istr, tid, k, v);
            arena[a.k_off + c] = stored.x;
            arena[a.v_off + c] = stored.y;
        } else {
            arena[a.k_off + c] = k;
            arena[a.v_off + c] = v;
        }
#else
        arena[a.k_off + c] = k;
        arena[a.v_off + c] = v;
#endif
        // No wave may overwrite this row's reduction while another wave reads it.
        __syncthreads();
    }
    if (!Prefix || !prefix.keep) { kt.store(kh); vt.store(vh); }
}


struct AttentionLds {
    float4 qs4[3][HD / 4];
    alignas(16) float rs[3][NREL];
    alignas(16) float kc[HD], vc[HD];
    float red[4][8];
    float ms[4][3], ls[4][3];
    float4 os[4][3][32];
};

template<bool Current, bool Packed>
__device__ __forceinline__ float4 load_history(
    const PagedArgs &chunk, float *act, const half *kv, uint g, uint pos, uint d, bool value
) {
    if constexpr (Current) {
        const auto &a = chunk.attn;
        const float *src = chunk.arena(act, pos - a.pos) + (value ? a.v_off : a.k_off) + g * HD + d;
        const auto v = *reinterpret_cast<const float4 *>(src);
#ifdef INK_KV8
        return v;
#else
        return make_float4(__half2float(__float2half_rn(v.x)), __half2float(__float2half_rn(v.y)),
                           __half2float(__float2half_rn(v.z)), __half2float(__float2half_rn(v.w)));
#endif
    } else if constexpr (Packed) {
        const uchar *row = v8_row(kv, pos - chunk.tile.start);
        const uint c = g * HD + d;
        if (!value) return to_f4(*reinterpret_cast<const hv4 *>(reinterpret_cast<const half *>(row) + c));
        const auto *q = reinterpret_cast<const signed char *>(row + 2 * V8_PLANE) + c;
        const float scale = v8_scale(row, g);
        return make_float4(q[0] * scale, q[1] * scale, q[2] * scale, q[3] * scale);
    } else {
#ifdef INK_KV8
        return ink_kv8::load4(kv + chunk.tile.word(pos, g, value), d);
#else
        return to_f4(*reinterpret_cast<const hv4 *>(kv + chunk.tile.word(pos, g, value) + d));
#endif
    }
}

template<bool Current, bool PageOutput = false, bool Packed = false>
__device__ __forceinline__ void attn_partial(
    const PagedArgs &chunk, const uchar *PB, float *act, const half *kv, uint row, uint sp,
    uint g, AttentionLds &lds, float *page_output = nullptr
) {
    const auto &a = chunk.attn;
    float *A = chunk.arena(act, row);
    const uint pos = a.pos + row;
    const uint first = Current ? a.pos : chunk.tile.start;
    const uint nkeys = Current ? row + 1 : chunk.tile.rows;
    float *const parts = PageOutput ? page_output : A + a.part_off;
    const uint part = ((g * 3) * PAGED_SPLITS + sp) * (HD + 2);
    constexpr uint head_stride = PAGED_SPLITS * (HD + 2);
    const uint tid = threadIdx.x, sg = tid >> 5, lane = tid & 31;
    auto &[qs4, rs, kc, vc, red, ms_, ls_, os_] = lds;

    const uint j0 = sp * PAGED_KEYS_PER_SPLIT, j1 = min(nkeys, j0 + PAGED_KEYS_PER_SPLIT);
    if (j0 >= j1) {
        if (PageOutput || chunk.initialize) {
            for (uint h = 0; h < 3; ++h) {
                float *P = parts + part + h * head_stride;
                if (tid == 0) { P[0] = -INFINITY; P[1] = 0.0f; }
                P[2 + tid] = 0.0f;
            }
        }
        return;
    }
    const bool owns = Current && j1 == nkeys;
    const float *qclip = (const float *) (PB + a.qclip_w);

    // ---- phase 1: raw values + partial norms
    float q[3];
    for (int h = 0; h < 3; h++) { const uint H = g * 3 + h; q[h] = A[a.q_off + H * HD + tid] * qclip[H * HD + tid]; }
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
        if (lane == 0) { red[sg][0] = s0; red[sg][1] = s1; red[sg][2] = s2; }
    }
    __syncthreads();
    // logit = (q.k)/sqrt(HD) + r.B[d] - sink  (bias + sink are unscaled, as llama.cpp folds them into the mask)
    for (int h = 0; h < 3; h++) {
        const float f = clamp(QK_CLIP / (sqrtf(sum_waves(red, h)) + 1e-6f), 0.0f, 1.0f) * chunk.tau[row] * 0.08838834764831845f;
        reinterpret_cast<float *>(qs4[h])[tid] = q[h] * f;
    }
    if (tid < 48) rs[tid / 16][tid % 16] = r * clamp(REL_CLIP / (sqrtf(rn) + 1e-6f), 0.0f, 1.0f) * chunk.tau[row];
    if (owns) {
        kc[tid] = A[a.k_off + g * HD + tid];
        vc[tid] = A[a.v_off + g * HD + tid];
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
        const uint p = first + min(j, j1 - 1);
        float acc[3] = {0.0f, 0.0f, 0.0f};
        if (Current && p == pos) {
            for (int c = 0; c < 8; c++) {
                const float4 kf = *reinterpret_cast<const float4 *>(&kc[pp * 32 + c * 4]);
                for (int h = 0; h < 3; h++) acc[h] += dot(qs4[h][pp * 8 + c], kf);
            }
        } else {
            for (int c = 0; c < 8; c++) {
                const uint offset = pp * 32 + c * 4;
                const float4 kf = load_history<Current, Packed>(chunk, act, kv, g, p, offset, false);
                for (int h = 0; h < 3; h++) acc[h] += dot(qs4[h][pp * 8 + c], kf);
            }
        }
        const uint d = pos - p;
        if (d < EXT) {
            const float4 bb = *reinterpret_cast<const float4 *>(relb + d * NREL + pp * 4);
            for (int h = 0; h < 3; h++) acc[h] += dot(rl[h], bb);
        }
        if (Current && a.lastbias != 0.0f && j == nkeys - 1) for (int h = 0; h < 3; h++) acc[h] += a.lastbias * 0.25f;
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
            const uint pq = first + jq;
            const float4 v = (Current && pq == pos)
                ? *reinterpret_cast<const float4 *>(&vc[lane * 4])
                : load_history<Current, Packed>(chunk, act, kv, g, pq, lane * 4, true);
            for (int h = 0; h < 3; h++) o[h] = fma4(o[h], simd_shuffle(pr[h], (int) (ks * 4)), v);
        }
    }
    // ---- merge the 4 waves' partial softmax states
    if (lane == 0) for (int h = 0; h < 3; h++) { ms_[sg][h] = m[h]; ls_[sg][h] = l[h]; }
    for (int h = 0; h < 3; h++) os_[sg][h][lane] = o[h];
    __syncthreads();
    float previous_m[3], previous_l[3];
    if constexpr (!PageOutput) {
        if (!chunk.initialize) {
            for (uint h = 0; h < 3; ++h) {
                const float *P = parts + part + h * head_stride;
                previous_m[h] = P[0];
                previous_l[h] = P[1];
            }
            // Capture shared scalar state before any wave replaces it.
            __syncthreads();
        }
    }
    for (int h = 0; h < 3; h++) {
        float M = -INFINITY;
        for (int s2 = 0; s2 < 4; s2++) M = max(M, ms_[s2][h]);
        float L = 0.0f, O = 0.0f;
        for (int s2 = 0; s2 < 4; s2++) {
            const float w = ms_[s2][h] == -INFINITY ? 0.0f : expf(ms_[s2][h] - M);
            L += w * ls_[s2][h];
            O += w * reinterpret_cast<const float *>(os_[s2][h])[tid];
        }
        float *P = parts + part + h * head_stride;
        if constexpr (!PageOutput) {
            if (!chunk.initialize && previous_m[h] != -INFINITY) {
                const float merged = max(M, previous_m[h]);
                const float old_weight = expf(previous_m[h] - merged);
                const float new_weight = expf(M - merged);
                L = old_weight * previous_l[h] + new_weight * L;
                O = old_weight * P[2 + tid] + new_weight * O;
                M = merged;
            }
        }
        if (tid == 0) { P[0] = M; P[1] = L; }
        P[2 + tid] = O;
    }
}

struct CombineArgs { uint part_off, nsplit, gate_off, out_off; };
__device__ __forceinline__ void attn_combine(float *A, const CombineArgs a, uint h, uint tid) {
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

} // namespace

INK_KERNEL(k_paged_kv_prepare) {
#ifdef INK_KV8
    kv_prepare(arg<PagedArgs>(packed_args), PB, A, CS, KV);
#else
    kv_prepare(arg<PagedArgs>(packed_args), PB, A, CS);
#endif
}

// Journal-capable prepare for a direct W4 trial: the same normalization and K/V
// writes as an ordinary dispatch, plus the row-0 convolution-input capture and the
// tap journal that k_commit_conv_prefix rewinds the chunk's CS from.
INK_KERNEL(k_paged_kv_prepare_prefix) {
#ifdef INK_KV8
    kv_prepare<true>(arg<PagedArgs>(packed_args), PB, A, CS, KV, VerifierPrefix::read(packed_args));
#else
    kv_prepare<true>(arg<PagedArgs>(packed_args), PB, A, CS, VerifierPrefix::read(packed_args));
#endif
}

INK_KERNEL(k_paged_attn_history) {
    __shared__ AttentionLds lds;
    attn_partial<false>(arg<PagedArgs>(packed_args), PB, A, KV, blockIdx.x, blockIdx.y, blockIdx.z, lds);
}

INK_KERNEL(k_paged_attn_history_v8) {
    __shared__ AttentionLds lds;
    attn_partial<false, false, true>(arg<PagedArgs>(packed_args), PB, A, KV, blockIdx.x, blockIdx.y, blockIdx.z, lds);
}

INK_KERNEL(k_paged_attn_current) {
    __shared__ AttentionLds lds;
    attn_partial<true>(arg<PagedArgs>(packed_args), PB, A, KV, blockIdx.x, blockIdx.y, blockIdx.z, lds);
}

INK_KERNEL(k_paged_attn_finish) {
    const auto chunk = arg<PagedArgs>(packed_args);
    const auto &a = chunk.attn;
    attn_combine(chunk.arena(A, blockIdx.y), {a.part_off, PAGED_SPLITS, a.gate_off, a.out_off},
                 blockIdx.x, threadIdx.x);
}

INK_KERNEL(k_paged_kv_pack) {
    const auto chunk = arg<PagedArgs>(packed_args);
    const uint c = blockIdx.y * HD + threadIdx.x;
    constexpr size_t width = NKV * HD;
    const float *row = chunk.arena(A, blockIdx.x);
    half *out = KV + chunk.tile.k_base.value() + size_t(blockIdx.x) * (2 * width);
    out[c] = __float2half_rn(row[chunk.attn.k_off + c]);
    out[width + c] = __float2half_rn(row[chunk.attn.v_off + c]);
}

// Commit this chunk's normalized FP32 K/V to the head-strided Full ring at the
// rows' physical ring slots, rounding to FP16 or quantizing to KV8 to match the ring.
INK_KERNEL(k_paged_kv_commit_recent) {
    const auto chunk = arg<PagedArgs>(packed_args);
    const auto &a = chunk.attn;
    const uint g = blockIdx.y, c = g * HD + threadIdx.x;
    const size_t slot = size_t(a.pos + blockIdx.x) % a.cap;
    const size_t head = size_t(g) * chunk.tile.head_stride.value();
    float *act = chunk.arena(A, blockIdx.x);
    half *k = KV + chunk.tile.k_base.value() + slot * chunk.tile.row_stride + head;
    half *v = KV + chunk.tile.v_base.value() + slot * chunk.tile.row_stride + head;
#ifdef INK_KV8
    ink_kv8::store(k, v, threadIdx.x, act[a.k_off + c], act[a.v_off + c]);
#else
    k[threadIdx.x] = __float2half_rn(act[a.k_off + c]);
    v[threadIdx.x] = __float2half_rn(act[a.v_off + c]);
#endif
}

extern "C" __global__ void k_paged_seal_v8(const half *source, uchar *target) {
    const uint g = blockIdx.y, lane = threadIdx.x, c = g * HD + lane;
    const half *row = source + size_t(blockIdx.x) * 2 * V8_PLANE;
    uchar *out = target + size_t(blockIdx.x) * V8_ROW_BYTES;
    const float x = __half2float(row[V8_PLANE + c]);
    reinterpret_cast<half *>(out)[c] = row[c];
    __shared__ float maxabs[HD];
    maxabs[lane] = fabsf(x);
    __syncthreads();
    for (uint stride = HD / 2; stride > 0; stride /= 2) {
        if (lane < stride) maxabs[lane] = fmaxf(maxabs[lane], maxabs[lane + stride]);
        __syncthreads();
    }
    if (lane == 0) {
        const float m = maxabs[0];
        half scale = __float2half_rn(m / 127.0f);
        if (__half2float(scale) * 127.0f < m) scale = __ushort_as_half(__half_as_ushort(scale) + 1);
        reinterpret_cast<half *>(out + 3 * V8_PLANE)[g] = scale;
        maxabs[0] = __half2float(scale);
    }
    __syncthreads();
    const float scale = maxabs[0];
    reinterpret_cast<signed char *>(out + 2 * V8_PLANE)[c] =
        static_cast<signed char>(scale > 0.0f ? __float2int_rn(x / scale) : 0);
}

extern "C" __global__ void k_paged_publish_v8(const half *page, uint64_t *table, uint index) {
    table[index] = reinterpret_cast<uint64_t>(page) | uint64_t(1);
}

extern "C" __global__ void k_paged_publish(const half *page, uint64_t *table, uint index) {
    table[index] = reinterpret_cast<uint64_t>(page);
}

template <bool V8>
__device__ __forceinline__ void paged_pages(
    const uchar *pb, float *act, const half *prefix, [[maybe_unused]] float *cs,
    const uint64_t *table, float *scratch, ArgPack packed_args
) {
    const auto params = arg<MultiArgs>(packed_args);
    auto chunk = params.chunk;
    const uint i = blockIdx.x, logical = params.first + i;
    const uint prefix_rows = params.prefix.rows;
    const uint prefix_pages = prefix_rows / PAGED_ROWS + (prefix_rows % PAGED_ROWS != 0);
    const half *kv;
    bool packed = false;
    if (logical < prefix_pages) {
        const uint start = logical * PAGED_ROWS;
        chunk.tile = params.prefix;
        chunk.tile.start = start;
        chunk.tile.rows = min(PAGED_ROWS, prefix_rows - start);
        chunk.tile.k_base = WideWords::from(params.prefix.word(start, 0, false));
        chunk.tile.v_base = WideWords::from(params.prefix.word(start, 0, true));
        kv = prefix;
    } else {
        const uint overflow = logical - prefix_pages;
        const uint start = prefix_rows + overflow * PAGED_ROWS;
        const uint words = chunk.attn.istr;
        chunk.tile = {start, min(PAGED_ROWS, chunk.attn.pos - start), {0, 0},
                      {NKV * words, 0}, 2 * NKV * words, {words, 0}};
        auto ptr = table[size_t(params.table_offset) + overflow];
        if constexpr (V8) { packed = ptr & 1; ptr &= ~uint64_t(1); }
        kv = reinterpret_cast<const half *>(ptr);
    }
    __shared__ AttentionLds lds;
    if (packed) {
        attn_partial<false, true, true>(chunk, pb, act, kv, 0, blockIdx.y, blockIdx.z, lds,
                                      scratch + i * PAGED_STATE_WORDS);
    } else {
        attn_partial<false, true>(chunk, pb, act, kv, 0, blockIdx.y, blockIdx.z, lds,
                             scratch + i * PAGED_STATE_WORDS);
    }
}

extern "C" __global__ __launch_bounds__(128) void k_paged_attn_pages(
    const uchar *pb, float *act, const half *prefix, float *cs,
    const uint64_t *table, float *scratch, ArgPack packed_args
) {
    paged_pages<false>(pb, act, prefix, cs, table, scratch, packed_args);
}

extern "C" __global__ __launch_bounds__(128) void k_paged_attn_pages_v8(
    const uchar *pb, float *act, const half *prefix, float *cs,
    const uint64_t *table, float *scratch, ArgPack packed_args
) {
    paged_pages<true>(pb, act, prefix, cs, table, scratch, packed_args);
}

extern "C" __global__ __launch_bounds__(128) void k_paged_attn_merge(
    float *act, const float *scratch, ArgPack packed_args
) {
    const auto params = arg<MultiArgs>(packed_args);
    const uint tid = threadIdx.x;
    const size_t offset = blockIdx.x * (HD + 2);
    float *p = params.chunk.arena(act, 0) + params.chunk.attn.part_off + offset;
    float m = -INFINITY, l = 0.0f, o = 0.0f;
    if (params.first != 0) {
        m = p[0]; l = p[1]; o = p[2 + tid];
        __syncthreads();
    }
    for (uint i = 0; i < params.count; ++i) {
        const float *q = scratch + i * PAGED_STATE_WORDS + offset;
        float M = q[0], L = q[1], O = q[2 + tid];
        if (M == -INFINITY) continue;
        if (m != -INFINITY) {
            const float merged = max(M, m);
            const float old_weight = expf(m - merged);
            const float new_weight = expf(M - merged);
            L = old_weight * l + new_weight * L;
            O = old_weight * o + new_weight * O;
            M = merged;
        }
        m = M; l = L; o = O;
    }
    if (tid == 0) { p[0] = m; p[1] = l; }
    p[2 + tid] = o;
}
