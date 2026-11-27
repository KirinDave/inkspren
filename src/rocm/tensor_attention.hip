#define INK_FULL_ATTN_ONLY
#define INK_TENSOR_ATTN_ONLY
#include "attention.hip"

namespace {
constexpr uint QTile = 16, KTile = 64, Wave = 32, Waves = 4, Fragment = 8;
constexpr float PScale = 2048.0f;
using F16x8 = _Float16 __attribute__((ext_vector_type(8)));
using F32x8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ F32x8 matrix(F16x8 a, F16x8 b, F32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

struct TensorLds {
    F16x8 q[QTile][HD / Fragment];
    float relative[QTile][NREL];
    float diagonal[QTile];
    float maxima[Waves * 2][QTile];
    float sums[Waves * 2][QTile];
    F16x8 prob[KTile / 16][Wave];
    // Pad the feature rows so key-strided V loads don't all use one LDS bank.
    F16x8 value[KTile][HD / Fragment + 1];
};

__device__ __forceinline__ void pack_queries(
    const FullAttentionArgs &chunk, const uchar *pb, float *act, uint head,
    uint start, uint valid, uint warp, uint lane, TensorLds &lds
) {
    const auto &a = chunk.attn;
    const auto *qclip = reinterpret_cast<const float *>(pb + a.qclip_w) + head * HD;
    const auto *rclip = reinterpret_cast<const float *>(pb + a.relclip_w) + head * NREL;
    for (uint q = warp; q < QTile; q += Waves) {
        // The tail still initializes all fragment rows used by the matrix lane groups.
        const bool active = q < valid;
        const float *query = chunk.arena(act, start + min(q, valid - 1));
        const float tau = active ? chunk.tau[start + q] : 0.0f;
        float raw[4], norm[4];
#pragma unroll
        for (uint i = 0; i < 4; ++i) {
            const uint d = i * Wave + lane;
            raw[i] = query[a.q_off + head * HD + d] * qclip[d];
            norm[i] = simd_sum(raw[i] * raw[i]);
        }
        const float factor = clamp(QK_CLIP / (sqrtf(norm[0] + norm[1] + norm[2] + norm[3]) + 1e-6f),
                                   0.0f, 1.0f) * tau * 0.08838834764831845f;
        float own = 0.0f;
        auto *packed = reinterpret_cast<_Float16 *>(lds.q[q]);
#pragma unroll
        for (uint i = 0; i < 4; ++i) {
            const uint d = i * Wave + lane;
            const float f = raw[i] * factor;
            packed[d] = static_cast<_Float16>(f);
            own += f * query[a.k_off + (head / 3) * HD + d];
        }
        own = simd_sum(own);
        if (lane == 0) lds.diagonal[q] = own;
        if (lane < NREL) {
            const float r = query[a.r_off + head * NREL + lane] * rclip[lane];
            float n = r * r;
#pragma unroll
            for (uint i = 1; i < NREL; i *= 2) n += simd_shuffle_xor(n, i);
            lds.relative[q][lane] = r * clamp(REL_CLIP / (sqrtf(n) + 1e-6f), 0.0f, 1.0f) * tau;
        }
    }
}

__device__ __forceinline__ float relative(const float *r, const float *basis, uint distance) {
    float bias = 0.0f;
    if (distance < EXT) {
        const float *b = basis + distance * NREL;
#pragma unroll
        for (uint i = 0; i < NREL; ++i) bias += r[i] * b[i];
    }
    return bias;
}
template<bool Sliding>
struct TensorHistory {
    const half *keys, *values;
    SlidingHistory staged;
    uint cache_head, stride;

    template<bool Value>
    __device__ __forceinline__ const half *row(uint key) const {
        if constexpr (Sliding) {
            if (key >= staged.start) {
                return staged.row(key) + (cache_head + (Value ? NKV : 0)) * stride;
            }
            static_assert((EXT & (EXT - 1)) == 0);
            key %= EXT; // Fixed-16k SWA uses exactly EXT physical rows.
        }
        return (Value ? values : keys) + key * stride;
    }
};

__device__ __forceinline__ F16x8 history8(const half *row, uint fragment) {
#ifdef INK_KV8
    const auto *p = ink_kv8::row(row);
    const float scale = ink_kv8::scale(ink_kv8::stored_code(p));
    F16x8 v;
#pragma unroll
    for (uint i = 0; i < Fragment; ++i) v[i] = static_cast<_Float16>(p[fragment * Fragment + i] * scale);
    return v;
#else
    return reinterpret_cast<const F16x8 *>(row)[fragment];
#endif
}
} // namespace

// Each CTA owns a full causal key traversal for 16 rows of one Q head. In the gfx12
// layout the B column stays fixed across a C lane's eight registers. Use Q as B in
// K·Q^T, then P^T as B in V^T·P^T, so each lane's output registers share a query.
template<bool Sliding>
__device__ __forceinline__ void tensor_attention(
    const FullAttentionArgs &chunk, uint stage_off, const uchar *PB, float *A, half *KV
) {
    const auto &a = chunk.attn;
    const uint start = blockIdx.x * QTile, head = blockIdx.y;
    const uint warp = threadIdx.x / Wave, lane = threadIdx.x % Wave;
    const uint q = lane % QTile, half_frag = lane / QTile;
    const uint valid = min(QTile, chunk.tokens - start), end = a.pos + start + valid;
    const bool active = q < valid;
    const uint pos = a.pos + start + q;
    const float *query = chunk.arena(A, start + min(q, valid - 1));
    const float sink = query[a.sink_off + head];
    const uint cache_head = head / 3;
    const TensorHistory<Sliding> history{
        KV + a.k_base + cache_head * a.gstr, KV + a.v_base + cache_head * a.gstr,
        {chunk.arena(A, 0) + stage_off, a.pos, chunk.arena_stride}, cache_head, a.istr,
    };
    const uint tile_pos = a.pos + start;
    const uint first = Sliding ? tile_pos + 1 - min(tile_pos + 1, (uint) EXT) : 0;
    const auto *bias = reinterpret_cast<const float *>(PB + a.relbias_w);
    __shared__ TensorLds lds;
    pack_queries(chunk, PB, A, head, start, valid, warp, lane, lds);
    __syncthreads();

    F16x8 qk[HD / 16];
#pragma unroll
    for (uint i = 0; i < HD / 16; ++i) qk[i] = lds.q[q][i * 2 + half_frag];
    F32x8 o0{}, o1{};
    float m = 0.0f, l = 1.0f;
    constexpr uint Blocks = HD / Fragment;
    for (uint kb = first; kb < end; kb += KTile) {
        const uint k_input = kb + warp * 16 + q;
        const uint k_output = kb + warp * 16 + half_frag * Fragment;
        const auto *k_row = k_input < end ? history.template row<false>(k_input) : nullptr;
        F32x8 score{};
#pragma unroll
        for (uint i = 0; i < HD / 16; ++i) {
            F16x8 k{};
            if (k_row) k = history8(k_row, i * 2 + half_frag);
            score = matrix(k, qk[i], score);
        }

        float tile_max = -INFINITY;
#pragma unroll
        for (uint i = 0; i < Fragment; ++i) {
            const uint key = k_output + i;
            if (active && key <= pos && (!Sliding || pos - key < EXT)) {
                const float dot = key == pos ? lds.diagonal[q] : score[i];
                score[i] = dot + relative(lds.relative[q], bias, pos - key) - sink;
            } else {
                score[i] = -INFINITY;
            }
            tile_max = max(tile_max, score[i]);
        }
        lds.maxima[warp * 2 + half_frag][q] = tile_max;
        for (uint i = threadIdx.x; i < KTile * Blocks; i += Waves * Wave) {
            const uint key = kb + i / Blocks;
            F16x8 v{};
            if (key < end) v = history8(history.template row<true>(key), i % Blocks);
            lds.value[i / Blocks][i % Blocks] = v;
        }
        __syncthreads();

        float mx = m;
#pragma unroll
        for (uint i = 0; i < Waves * 2; ++i) mx = max(mx, lds.maxima[i][q]);
        const float scale = expf(m - mx);
        F16x8 p{};
        float ll = 0.0f;
        float p_own = 0.0f;
        const bool has_own = active && pos >= kb && pos < kb + KTile;
#pragma unroll
        for (uint i = 0; i < Fragment; ++i) {
            const float weight = expf(score[i] - mx);
            ll += weight;
            if (has_own && k_output + i == pos) p_own = weight * PScale;
            else p[i] = static_cast<_Float16>(weight * PScale);
        }
        lds.sums[warp * 2 + half_frag][q] = ll;
        lds.prob[warp][lane] = p;
        __shared__ float diagonal_prob[QTile];
        if (has_own && pos >= k_output && pos < k_output + Fragment) diagonal_prob[q] = p_own;
        __syncthreads();

        float sum = 0.0f;
#pragma unroll
        for (uint i = 0; i < Waves * 2; ++i) sum += lds.sums[i][q];
        l = l * scale + sum;
        m = mx;
        o0 *= scale;
        o1 *= scale;
#pragma unroll
        for (uint i = 0; i < KTile / 16; ++i) {
            F16x8 v0, v1;
#pragma unroll
            for (uint j = 0; j < Fragment; ++j) {
                const auto *v = reinterpret_cast<const _Float16 *>(lds.value[i * 16 + half_frag * Fragment + j]);
                v0[j] = v[warp * 32 + q];
                v1[j] = v[warp * 32 + 16 + q];
            }
            const F16x8 p_tile = lds.prob[i][lane];
            o0 = matrix(v0, p_tile, o0);
            o1 = matrix(v1, p_tile, o1);
        }
        if (has_own) {
            const float p0 = diagonal_prob[q];
            const float *current = query + a.v_off + cache_head * HD + warp * 32 + half_frag * Fragment;
#pragma unroll
            for (uint i = 0; i < Fragment; ++i) {
                o0[i] += p0 * current[i];
                o1[i] += p0 * current[i + 16];
            }
        }
        __syncthreads();
    }
    if (active) {
        float *out = chunk.arena(A, start + q) + a.out_off + head * HD;
        const float *gate = query + a.gate_off + head * HD;
        const uint d = warp * 32 + half_frag * Fragment;
#pragma unroll
        for (uint i = 0; i < Fragment; ++i) {
            out[d + i] = (o0[i] / (l * PScale)) * sigm(gate[d + i]);
            out[d + i + 16] = (o1[i] / (l * PScale)) * sigm(gate[d + i + 16]);
        }
    }
}

#ifdef INK_SWA_TENSOR
INK_KERNEL(k_swa_attn_tensor) {
    const auto args = arg<SlidingAttentionArgs>(packed_args);
    tensor_attention<true>(args.chunk, args.kv_stage_off, PB, A, KV);
}
#else
INK_KERNEL(k_full_attn_tensor) {
    const auto chunk = arg<FullAttentionArgs>(packed_args);
    tensor_attention<false>(chunk, 0, PB, A, KV);
}
#endif
