#include "decode_common.h"
#include "routed_q4_layout.h"
#include "routed_q4_scratch.h"

namespace {
using namespace ink_routed_gu;
using namespace ink_routed_q4;
using ink_quant::block_q4_K;

constexpr uint columns = 16, groups_per_block = 8, groups_per_row = E / 32;
static_assert(groups_per_block * columns == 128);

__device__ __forceinline__ uint expert_of(float *arena, MoeBatchArgs batch, uint assignment) {
    const float id = batch.arena(arena, assignment / TOPK)[batch.moe.sel_off + assignment % TOPK];
    return id >= 0 && id < NEXP ? uint(id) : NEXP;
}

__device__ __forceinline__ I32x2 fragment(const block_q4_K &w, uint group, uint octet) {
    return {int32_t(nibble_word(w.qs, group, 2 * octet)),
            int32_t(nibble_word(w.qs, group, 2 * octet + 1))};
}

__device__ __forceinline__ void matrix(const uchar *weights, float *arena, const ActivationGroup *q8,
    const uint *permutation, Tile tile, MoeBatchArgs batch, const HotWeights &hot,
    ActivationGroup (&staged)[groups_per_block][columns]) {
    const uint lane = threadIdx.x % 32, column = lane % columns, plane = lane / columns;
    const uint channel = (blockIdx.x * 4 + threadIdx.x / 32) * columns;
    const auto &m = batch.moe;
    const ulong base = (ulong(m.gu_hi) << 32 | m.gu_lo) + ulong(tile.expert) * m.gu_expert_bytes;
    const auto *expert = hot.expert(weights + base, tile.expert, m.gu_expert_bytes, hot.gu_lo, hot.gu_hi);
    const auto *wg = reinterpret_cast<const block_q4_K *>(expert + ulong(channel + column) * m.gu_row_bytes);
    const auto *wu = reinterpret_cast<const block_q4_K *>(expert + ulong(FF + channel + column) * m.gu_row_bytes);
    const uint load_col = threadIdx.x % columns, load_group = threadIdx.x / columns;
    const uint load_token = load_col < tile.count ? permutation[tile.first + load_col] / TOPK : 0;
    F32x8 gate{}, up{};
    for (uint b = 0; b < E / 256; ++b) {
        auto &dst = staged[load_group][load_col];
        const auto &src = q8[load_token * groups_per_row + b * groups_per_block + load_group];
        // Padded tokens neither read a packed row nor write an output.
        if (load_col < tile.count) dst = src;
        else dst = {};
        __syncthreads();
        const float gd = __half2float(wg[b].d), gm = __half2float(wg[b].dmin);
        const float ud = __half2float(wu[b].d), um = __half2float(wu[b].dmin);
        for (uint g = 0; g < groups_per_block; ++g) {
            const auto &x = staged[g][column];
            const WmmaS8Frag b0 = q8_wmma_words(x.values, 0, plane);
            const WmmaS8Frag b1 = q8_wmma_words(x.values, 1, plane);
            const auto ng = ink_wmma_s8_native(ink_wmma_prep_s8(fragment(wg[b], g, plane + 2)), b1,
                ink_wmma_s8_native(ink_wmma_prep_s8(fragment(wg[b], g, plane)), b0, I32x8{}));
            const auto nu = ink_wmma_s8_native(ink_wmma_prep_s8(fragment(wu[b], g, plane + 2)), b1,
                ink_wmma_s8_native(ink_wmma_prep_s8(fragment(wu[b], g, plane)), b0, I32x8{}));
            const auto gs = scale_min(wg[b].scales, g), us = scale_min(wu[b].scales, g);
            const float cgd = gd * gs.scale, cgm = gm * gs.min;
            const float cud = ud * us.scale, cum = um * us.min;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                const uint row = ink_wmma_row(plane, i);
                const float qsum = float(x.sum), dx = x.values.d;
                // The unsigned nibble dot alone omits Q4_K's affine minimum.
                gate[i] += dx * (ink_shfl32(cgd, int(row)) * float(ng[i]) - ink_shfl32(cgm, int(row)) * qsum);
                up[i] += dx * (ink_shfl32(cud, int(row)) * float(nu[i]) - ink_shfl32(cum, int(row)) * qsum);
            }
        }
        __syncthreads();
    }
    gate = ink_wmma_finish(gate);
    up = ink_wmma_finish(up);
    if (column >= tile.count) return;
    const uint assignment = permutation[tile.first + column];
    float *out = batch.arena(arena, assignment / TOPK) + m.act_off + (assignment % TOPK) * FF + channel + plane * 8;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        const float g = gate[i], u = up[i];
        out[i] = m.beta * tanhf(g / m.beta) * sigm(g) * (m.lbeta > 0 ? m.lbeta * tanhf(u / m.lbeta) : u);
    }
}
} // namespace

extern "C" __global__ __launch_bounds__(256) void k_q4_route_plan(float *arena, MoeBatchArgs batch,
    uint *scratch) {
    const Scratch work{scratch, batch.token_count};
    auto *permutation = work.perm(), *sparse = work.sparse(), *total = work.total();
    auto *tiles = work.tiles();
    __shared__ uint counts[NEXP], next[NEXP], first[NEXP], tile_first[NEXP];
    const uint lane = threadIdx.x, n = batch.token_count * TOPK;
    if (lane < NEXP) counts[lane] = 0;
    __syncthreads();
    for (uint a = lane; a < n; a += blockDim.x) {
        const uint e = expert_of(arena, batch, a);
        if (e < NEXP) atomicAdd(&counts[e], 1u);
    }
    __syncthreads();
    if (lane == 0) {
        uint matrix_rows = 0, sparse_rows = 0, jobs = 0;
        for (uint e = 0; e < NEXP; ++e) {
            const uint c = counts[e];
            if (c >= 8) {
                first[e] = next[e] = matrix_rows;
                tile_first[e] = jobs;
                matrix_rows += c;
                jobs += (c + columns - 1) / columns;
            } else {
                next[e] = sparse_rows;
                sparse_rows += c;
            }
        }
        total[0] = sparse_rows;
        total[1] = jobs;
    }
    __syncthreads();
    for (uint a = lane; a < n; a += blockDim.x) {
        const uint e = expert_of(arena, batch, a);
        if (e >= NEXP) continue;
        auto *dst = counts[e] >= 8 ? permutation : sparse;
        dst[atomicAdd(&next[e], 1u)] = a;
    }
    if (lane < NEXP && counts[lane] >= 8)
        for (uint i = 0; i < counts[lane]; i += columns)
            tiles[tile_first[lane] + i / columns] = {lane, first[lane] + i, min(columns, counts[lane] - i)};
}

extern "C" __global__ __launch_bounds__(128) void k_q4_route_quantize(float *arena, MoeBatchArgs batch,
    uint *scratch) {
    const Scratch work{scratch, batch.token_count};
    if (work.total()[1] == 0) return;
    const uint g = blockIdx.x * 16 + threadIdx.x / 8, part = threadIdx.x % 8;
    if (g >= groups_per_row) return;
    auto &out = work.quant()[blockIdx.y * groups_per_row + g];
    const uint packed = quantize_q8_part(batch.arena(arena, blockIdx.y) + batch.moe.x_off + 32 * g, out.values, part);
    int32_t sum = 0;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) sum += int8_t(uint8_t(packed >> (8 * i)));
    for (uint offset = 4; offset != 0; offset /= 2) sum += ink_subwarp_xor<8>(sum, int(offset));
    if (part == 0) out.sum = sum;
}

extern "C" __global__ __launch_bounds__(128) void k_q4_route_matrix(const uchar *weights, float *arena,
    HotArgs<MoeBatchArgs> args, uint *scratch) {
    const auto &batch = args.moe;
    const Scratch work{scratch, batch.token_count};
    __shared__ ActivationGroup staged[groups_per_block][columns];
    for (uint j = blockIdx.y; j < work.total()[1]; j += gridDim.y)
        matrix(weights, arena, work.quant(), work.perm(), work.tiles()[j], batch, args.hot, staged);
}
