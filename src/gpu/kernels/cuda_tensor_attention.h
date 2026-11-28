#pragma once

namespace {
constexpr uint TileHalf = 8, LaneGroup = 4;
static_assert(QTile == 16 && KTile == Waves * 16 && HD == Waves * 32);

struct TensorLds {
    F16x8 q[QTile][HD / Fragment];
    float relative[QTile][NREL];
    float diagonal[QTile];
    float maxima[Waves][QTile];
    float sums[Waves][QTile];
    float diagonal_prob[QTile];
    uint32_t prob[QTile][KTile / 2];
    uint32_t value[HD][KTile / 2 + 1]; // Pad feature stride for the transpose.
};

__device__ __forceinline__ uint32_t pair_bits(const ink_f16 *x) {
    uint32_t bits;
    // Q rows and FP16 history rows are aligned; every offset selects an even lane.
    ink_memcpy(&bits, __builtin_assume_aligned(x, sizeof(bits)), sizeof(bits));
    return bits;
}

__device__ __forceinline__ uint32_t pack_pair(half2 x) {
    uint32_t bits;
    ink_memcpy(&bits, &x, sizeof(bits));
    return bits;
}

__device__ __forceinline__ uint32_t key_pair(const half *row, uint d) {
#ifdef INK_KV8
    const auto *p = ink_kv8::row(row);
    const float scale = ink_kv8::scale(ink_kv8::stored_code(p));
    return pack_pair(__floats2half2_rn(p[d] * scale, p[d + 1] * scale));
#else
    return pair_bits(row + d);
#endif
}

// One lane owns two query rows (g,g+8) and two contiguous columns per N8.
// P is the left operand for PV, so the query row ownership never changes.
struct NativeTile {
    float c[2][2][2]{}; // N8, row half, adjacent column

    __device__ __forceinline__ void add(
        uint n, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
    ) {
        auto &x = c[n];
        ink_cuda_mma::mma_f16_m16n8k16(a0, a1, a2, a3, b0, b1, x[0][0], x[0][1], x[1][0], x[1][1]);
    }
};

__device__ __forceinline__ void stage_values(
    const F16x8 &lo, const F16x8 &hi, uint feature, uint pair, TensorLds &lds
) {
#pragma unroll
    for (uint i = 0; i < Fragment; ++i) {
        lds.value[feature + i][pair] = pack_pair(__halves2half2(lo[i], hi[i]));
    }
}
} // namespace

template<bool Sliding>
__device__ __forceinline__ void tensor_attention(
    const FullAttentionArgs &chunk, uint stage_off, const uchar *PB, float *A, half *KV
) {
    const auto &a = chunk.attn;
    const uint start = blockIdx.x * QTile, head = blockIdx.y;
    const uint warp = threadIdx.x / Wave, lane = threadIdx.x % Wave;
    const uint g = lane / LaneGroup, t = lane % LaneGroup, col = 2 * t;
    const uint valid = min(QTile, chunk.tokens - start), end = a.pos + start + valid;
    const uint cache_head = head / 3, tile_pos = a.pos + start;
    const uint first = Sliding ? tile_pos + 1 - min(tile_pos + 1, uint(EXT)) : 0;
    const auto *bias = reinterpret_cast<const float *>(PB + a.relbias_w);
    const TensorHistory<Sliding> history{
        KV + a.k_base + cache_head * a.gstr, KV + a.v_base + cache_head * a.gstr,
        {chunk.arena(A, 0) + stage_off, a.pos, chunk.arena_stride}, cache_head, a.istr,
    };
    __shared__ TensorLds lds;
    pack_queries(chunk, PB, A, head, start, valid, warp, lane, lds);
    __syncthreads();

    const ink_f16 *q0 = reinterpret_cast<const ink_f16 *>(lds.q[g]);
    const ink_f16 *q1 = reinterpret_cast<const ink_f16 *>(lds.q[g + TileHalf]);
    uint32_t q[HD / 16][4];
#pragma unroll
    for (uint d = 0; d < HD / 16; ++d) {
        const uint at = d * 16 + col;
        q[d][0] = pair_bits(q0 + at);
        q[d][1] = pair_bits(q1 + at);
        q[d][2] = pair_bits(q0 + at + TileHalf);
        q[d][3] = pair_bits(q1 + at + TileHalf);
    }

    const uint qrow[2]{g, g + TileHalf};
    const uint pos[2]{tile_pos + qrow[0], tile_pos + qrow[1]};
    const bool active[2]{qrow[0] < valid, qrow[1] < valid};
    const float *query[2]{chunk.arena(A, start + min(qrow[0], valid - 1)),
                          chunk.arena(A, start + min(qrow[1], valid - 1))};
    const float sink[2]{query[0][a.sink_off + head], query[1][a.sink_off + head]};
    NativeTile out0, out1;
    // Seed the online softmax with the zero-logit sink.
    float peak[2]{0.0f, 0.0f}, mass[2]{1.0f, 1.0f};
    for (uint kb = first; kb < end; kb += KTile) {
        const uint key_base = kb + warp * 16;
        NativeTile score;
#pragma unroll
        for (uint n = 0; n < 2; ++n) {
            const uint key = key_base + g + n * TileHalf;
            const auto *row = key < end ? history.template row<false>(key) : nullptr;
#pragma unroll
            for (uint d = 0; d < HD / 16; ++d) {
                const uint at = d * 16 + col;
                const uint32_t lo = row ? key_pair(row, at) : 0;
                const uint32_t hi = row ? key_pair(row, at + TileHalf) : 0;
                score.add(n, q[d][0], q[d][1], q[d][2], q[d][3], lo, hi);
            }
        }

#pragma unroll
        for (uint r = 0; r < 2; ++r) {
            float high = -INFINITY;
#pragma unroll
            for (uint n = 0; n < 2; ++n) {
#pragma unroll
                for (uint p = 0; p < 2; ++p) {
                    const uint key = key_base + n * TileHalf + col + p;
                    float &s = score.c[n][r][p];
                    if (active[r] && key <= pos[r] && (!Sliding || pos[r] - key < EXT)) {
                        const float dot = key == pos[r] ? lds.diagonal[qrow[r]] : s;
                        s = dot + relative(lds.relative[qrow[r]], bias, pos[r] - key) - sink[r];
                    } else s = -INFINITY;
                    high = max(high, s);
                }
            }
            high = max(high, ink_subwarp_xor<LaneGroup>(high, 1));
            high = max(high, ink_subwarp_xor<LaneGroup>(high, 2));
            if (t == 0) lds.maxima[warp][qrow[r]] = high;
        }

        // PV's B operand needs adjacent keys for one feature; stage that transpose once.
        constexpr uint Blocks = HD / Fragment;
        for (uint i = threadIdx.x; i < KTile / 2 * Blocks; i += Waves * Wave) {
            const uint pair = i / Blocks, fragment = i % Blocks, key = kb + 2 * pair;
            F16x8 lo{}, hi{};
            if (key < end) lo = history8(history.template row<true>(key), fragment);
            if (key + 1 < end) hi = history8(history.template row<true>(key + 1), fragment);
            stage_values(lo, hi, fragment * Fragment, pair, lds);
        }
        __syncthreads();

        float rescale[2];
#pragma unroll
        for (uint r = 0; r < 2; ++r) {
            float high = peak[r];
#pragma unroll
            for (uint w = 0; w < Waves; ++w) high = max(high, lds.maxima[w][qrow[r]]);
            rescale[r] = expf(peak[r] - high);
            peak[r] = high;
            float sum = 0.0f;
#pragma unroll
            for (uint n = 0; n < 2; ++n) {
                float prob[2];
#pragma unroll
                for (uint p = 0; p < 2; ++p) {
                    const uint key = key_base + n * TileHalf + col + p;
                    const float w = expf(score.c[n][r][p] - high);
                    sum += w;
                    if (active[r] && key == pos[r]) {
                        lds.diagonal_prob[qrow[r]] = w * PScale;
                        prob[p] = 0.0f;
                    } else prob[p] = w * PScale;
                }
                lds.prob[qrow[r]][warp * 8 + n * 4 + t] = pack_pair(__floats2half2_rn(prob[0], prob[1]));
            }
            sum += ink_subwarp_xor<LaneGroup>(sum, 1);
            sum += ink_subwarp_xor<LaneGroup>(sum, 2);
            if (t == 0) lds.sums[warp][qrow[r]] = sum;
        }
        __syncthreads();

#pragma unroll
        for (uint r = 0; r < 2; ++r) {
            float sum = 0.0f;
#pragma unroll
            for (uint w = 0; w < Waves; ++w) sum += lds.sums[w][qrow[r]];
            mass[r] = mass[r] * rescale[r] + sum;
#pragma unroll
            for (uint n = 0; n < 2; ++n) {
#pragma unroll
                for (uint p = 0; p < 2; ++p) {
                    out0.c[n][r][p] *= rescale[r];
                    out1.c[n][r][p] *= rescale[r];
                }
            }
        }
#pragma unroll
        for (uint k = 0; k < KTile / 16; ++k) {
            const uint at = k * 8 + t;
            const uint32_t a0 = lds.prob[qrow[0]][at], a1 = lds.prob[qrow[1]][at];
            const uint32_t a2 = lds.prob[qrow[0]][at + 4], a3 = lds.prob[qrow[1]][at + 4];
#pragma unroll
            for (uint n = 0; n < 2; ++n) {
                const uint d = warp * 32 + n * TileHalf + g;
                out0.add(n, a0, a1, a2, a3, lds.value[d][at], lds.value[d][at + 4]);
                out1.add(n, a0, a1, a2, a3, lds.value[d + 16][at], lds.value[d + 16][at + 4]);
            }
        }
#pragma unroll
        for (uint r = 0; r < 2; ++r) {
            if (active[r] && pos[r] >= kb && pos[r] < kb + KTile) {
                const float own = lds.diagonal_prob[qrow[r]];
                const float *v = query[r] + a.v_off + cache_head * HD;
#pragma unroll
                for (uint n = 0; n < 2; ++n) {
#pragma unroll
                    for (uint p = 0; p < 2; ++p) {
                        const uint d = warp * 32 + n * TileHalf + col + p;
                        out0.c[n][r][p] += own * v[d];
                        out1.c[n][r][p] += own * v[d + 16];
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (uint r = 0; r < 2; ++r) {
        if (active[r]) {
            float *out = chunk.arena(A, start + qrow[r]) + a.out_off + head * HD;
            const float *gate = query[r] + a.gate_off + head * HD;
#pragma unroll
            for (uint n = 0; n < 2; ++n) {
#pragma unroll
                for (uint p = 0; p < 2; ++p) {
                    const uint d = warp * 32 + n * TileHalf + col + p;
                    out[d] = (out0.c[n][r][p] / (mass[r] * PScale)) * sigm(gate[d]);
                    out[d + 16] = (out1.c[n][r][p] / (mass[r] * PScale)) * sigm(gate[d + 16]);
                }
            }
        }
    }
}
