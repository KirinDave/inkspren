#include "paged_attention.h"
#include "paged_v8.h"
#ifdef INK_KV8
#include "kv8_device.h"
#endif

namespace {
constexpr uint QTile = 16, KTile = 64, Wave = 32, Waves = 4, Fragment = 8;
constexpr float PScale = 2048.0f;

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
    const PagedArgs &chunk, const uchar *pb, float *act, uint head,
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
        auto *packed = reinterpret_cast<ink_f16 *>(lds.q[q]);
#pragma unroll
        for (uint i = 0; i < 4; ++i) {
            const uint d = i * Wave + lane;
            const float f = raw[i] * factor;
            packed[d] = ink_to_f16(f);
            own += f * query[a.k_off + (head / 3) * HD + d];
        }
        own = simd_sum(own);
        if (lane == 0) lds.diagonal[q] = own;
        if (lane < NREL) {
            const float r = query[a.r_off + head * NREL + lane] * rclip[lane];
            float n = r * r;
#pragma unroll
            for (uint i = 1; i < NREL; i *= 2) n += ink_subwarp_xor<16>(n, int(i));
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

// Preload query fragments into registers on gfx12/CUDA (32 VGPRs) to avoid
// re-reading LDS across key tiles; on gfx11 each replicated WmmaF16Frag is
// twice as wide, so stream directly from LDS with zero extra VGPRs or shuffles.
struct QueryFragments {
#if defined(__GFX11__)
    const F16x8 *q_row = nullptr;

    __device__ __forceinline__ void load_from(const F16x8 *row, uint32_t) {
        q_row = row;
    }

    __device__ __forceinline__ WmmaF16Frag at(uint32_t i, uint32_t half_frag) const {
        return ink_wmma_f16_from_planes(
            [&](uint32_t p) { return q_row[i * 2 + p]; },
            half_frag);
    }
#else
    F16x8 qk[HD / 16];

    __device__ __forceinline__ void load_from(const F16x8 *row, uint32_t half_frag) {
#pragma unroll
        for (uint32_t i = 0; i < HD / 16; ++i) {
            qk[i] = row[i * 2 + half_frag];
        }
    }

    __device__ __forceinline__ WmmaF16Frag at(uint32_t i, uint32_t) const {
        return qk[i];
    }
#endif
};
} // namespace

template<bool Current, bool Value, bool Packed>
__device__ __forceinline__ F16x8 page_fragment(const PagedArgs &a,
    float *act, const half *kv, uint group, uint key, uint frag) {
    if constexpr (Current) {
        const float *src = a.arena(act, key - a.attn.pos) +
            (Value ? a.attn.v_off : a.attn.k_off) + group * HD + frag * Fragment;
        F16x8 value;
#pragma unroll
        for (uint i = 0; i < Fragment; ++i) value[i] = ink_to_f16(src[i]);
        return value;
    } else if constexpr (Packed) {
        const uchar *row = v8_row(kv, key - a.tile.start);
        const uint channel = group * HD + frag * Fragment;
        if constexpr (!Value) return *reinterpret_cast<const F16x8 *>(reinterpret_cast<const half *>(row) + channel);
        const float scale = v8_scale(row, group);
        const auto *code = reinterpret_cast<const signed char *>(row + 2 * V8_PLANE) + channel;
        F16x8 value;
#pragma unroll
        for (uint i = 0; i < Fragment; ++i) value[i] = ink_to_f16(code[i] * scale);
        return value;
    } else {
        const size_t word = a.tile.word(key, group, Value);
#ifdef INK_KV8
        const auto *p = ink_kv8::row(kv + word);
        const float scale = ink_kv8::scale(ink_kv8::stored_code(p));
        F16x8 v;
#pragma unroll
        for (uint i = 0; i < Fragment; ++i) v[i] = ink_to_f16(p[frag * Fragment + i] * scale);
        return v;
#else
        return reinterpret_cast<const F16x8 *>(kv + word)[frag];
#endif
    }
}

// Each CTA owns a full causal key traversal for 16 rows of one Q head. In the gfx12
// layout the B column stays fixed across a C lane's eight registers. Use Q as B in
// K·Q^T, then P^T as B in V^T·P^T, so each lane's output registers share a query.
template<bool Current, bool Packed = false>
__device__ __forceinline__ void paged_tensor(const PagedArgs &chunk,
    const uchar *PB, float *A, const half *KV, TensorLds &lds, float *diagonal_prob) {
    const auto &a = chunk.attn;
    const uint start = blockIdx.x * QTile, head = blockIdx.y;
    const uint warp = threadIdx.x / Wave, lane = threadIdx.x % Wave;
    const uint q = lane % QTile, half_frag = lane / QTile;
    const uint valid = min(QTile, chunk.tokens - start);
    const uint key_first = Current ? a.pos : chunk.tile.start;
    const uint end = Current ? a.pos + start + valid : chunk.tile.start + chunk.tile.rows;
    const bool active = q < valid;
    const uint pos = a.pos + start + q;
    const float *query = chunk.arena(A, start + min(q, valid - 1));
    const float sink = query[a.sink_off + head];
    const uint cache_head = head / 3;
    const auto *bias = reinterpret_cast<const float *>(PB + a.relbias_w);
    pack_queries(chunk, PB, A, head, start, valid, warp, lane, lds);
    __syncthreads();

    QueryFragments q_frags;
    q_frags.load_from(lds.q[q], half_frag);
    F32x8 o0{}, o1{};
    float m = 0.0f, l = 1.0f;
    constexpr uint Blocks = HD / Fragment;
    // These states occupy a prefix of the original vector split scratch. A
    // query/head pair has one CTA owner, even when multiple history pages exist.
    float *state = chunk.arena(A, start + min(q, valid - 1)) + a.part_off + head * (HD + 2);
    const uint feature = warp * 32 + half_frag * Fragment;
    if (!chunk.initialize && active) {
        m = state[0];
        l = state[1];
#pragma unroll
        for (uint i = 0; i < Fragment; ++i) {
            o0[i] = state[2 + feature + i];
            o1[i] = state[2 + feature + i + 16];
        }
        o0 = ink_wmma_enter(o0);
        o1 = ink_wmma_enter(o1);
    }
    for (uint kb = key_first; kb < end; kb += KTile) {
        const uint k_input = kb + warp * 16 + q;
        const uint k_base = kb + warp * 16;
        F32x8 score{};
#pragma unroll
        for (uint i = 0; i < HD / 16; ++i) {
            F16x8 k{};
            if (k_input < end) {
                k = page_fragment<Current, false, Packed>(chunk, A, KV, cache_head, k_input, i * 2 + half_frag);
            }
            const WmmaF16Frag kf = ink_wmma_prep_f16(k);
            score = ink_wmma_f16_native(kf, q_frags.at(i, half_frag), score);
        }

        float tile_max = -INFINITY;
#pragma unroll
        for (uint i = 0; i < Fragment; ++i) {
            const uint key = k_base + ink_wmma_row(half_frag, i);
            if (active && key < end && key <= pos) {
                const float dot = Current && key == pos ? lds.diagonal[q] + a.lastbias : score[i];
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
            if (key < end) v = page_fragment<Current, true, Packed>(chunk, A, KV, cache_head, key, i % Blocks);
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
        bool wrote_own = false;
        const bool has_own = Current && active && pos >= kb && pos < kb + KTile;
#pragma unroll
        for (uint i = 0; i < Fragment; ++i) {
            const uint key = k_base + ink_wmma_row(half_frag, i);
            const float weight = expf(score[i] - mx);
            ll += weight;
            if (has_own && key == pos) {
                p_own = weight * PScale;
                wrote_own = true;
            } else {
                p[i] = ink_to_f16(weight * PScale);
            }
        }
        lds.sums[warp * 2 + half_frag][q] = ll;
        lds.prob[warp][lane] = p;
        if (wrote_own) diagonal_prob[q] = p_own;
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
            auto load_v = [&](uint col) {
                return ink_wmma_f16_from_planes(
                    [&](uint32_t p) {
                        F16x8 half_v;
#pragma unroll
                        for (uint j = 0; j < Fragment; ++j) {
                            const auto *v = reinterpret_cast<const ink_f16 *>(lds.value[i * 16 + p * Fragment + j]);
                            half_v[j] = v[col];
                        }
                        return half_v;
                    },
                    half_frag);
            };
            const WmmaF16Frag v0 = load_v(warp * 32 + q);
            const WmmaF16Frag v1 = load_v(warp * 32 + 16 + q);
            const WmmaF16Frag p_tile = ink_wmma_prep_prob(lds.prob[i][lane]);
            o0 = ink_wmma_f16_native(v0, p_tile, o0);
            o1 = ink_wmma_f16_native(v1, p_tile, o1);
        }
        if (has_own) {
            const float p0 = diagonal_prob[q];
            const float *current = query + a.v_off + cache_head * HD + warp * 32;
#pragma unroll
            for (uint i = 0; i < Fragment; ++i) {
                const uint r = ink_wmma_row(half_frag, i);
                o0[i] += p0 * current[r];
                o1[i] += p0 * current[r + 16];
            }
        }
        __syncthreads();
    }
    if (!active) return;
    o0 = ink_wmma_finish(o0);
    o1 = ink_wmma_finish(o1);
    if constexpr (!Current) {
        if (warp == 0 && half_frag == 0) { state[0] = m; state[1] = l; }
#pragma unroll
        for (uint i = 0; i < Fragment; ++i) {
            state[2 + feature + i] = o0[i];
            state[2 + feature + i + 16] = o1[i];
        }
    } else {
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

INK_KERNEL(k_paged_tensor_history) {
    __shared__ TensorLds lds;
    __shared__ float diagonal[QTile];
    paged_tensor<false>(arg<PagedArgs>(packed_args), PB, A, KV, lds, diagonal);
}
INK_KERNEL(k_paged_tensor_history_v8) {
    __shared__ TensorLds lds;
    __shared__ float diagonal[QTile];
    paged_tensor<false, true>(arg<PagedArgs>(packed_args), PB, A, KV, lds, diagonal);
}

INK_KERNEL(k_paged_tensor_current) {
    __shared__ TensorLds lds;
    __shared__ float diagonal[QTile];
    paged_tensor<true>(arg<PagedArgs>(packed_args), PB, A, KV, lds, diagonal);
}
