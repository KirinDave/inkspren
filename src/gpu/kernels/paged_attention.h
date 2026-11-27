#pragma once

#include "decode_common.h"

// The paged readers share the native projection/convolution argument layout.
struct alignas(4) AttnArgs {
    uint pos, nkeys, first_pos, ring, cap, k_base, v_base, cs_off;
    uint q_off, k_off, v_off, r_off, sink_off; int kdyn_off, vdyn_off; uint part_off;
    uint kconv_w, vconv_w, qclip_w, relclip_w, relbias_w; float tau; uint kps, nsplit;
    uint ctr, gate_off, out_off, pad;      // ctr and pad belong to the dropped fused combine
    uint sp0, noown, gstr, istr, idx0; float lastbias;
};
static_assert(sizeof(AttnArgs) == 136);

constexpr uint PAGED_ROWS = 1024, PAGED_SPLITS = 8, PAGED_MAX_QUERIES = 128;
constexpr uint PAGED_KEYS_PER_SPLIT = PAGED_ROWS / PAGED_SPLITS;
constexpr size_t PAGED_STATE_WORDS = NH * PAGED_SPLITS * (HD + 2);

struct WideWords {
    uint low, high;

    __device__ __forceinline__ size_t value() const {
        return size_t(low) | (size_t(high) << 32);
    }
    __device__ __forceinline__ static WideWords from(size_t n) {
        return {static_cast<uint>(n), static_cast<uint>(n >> 32)};
    }
};
static_assert(sizeof(size_t) == 8 && sizeof(WideWords) == 8);

struct HistoryTile {
    uint start, rows;
    WideWords k_base, v_base;
    uint row_stride;
    WideWords head_stride;

    __device__ __forceinline__ size_t word(uint row, uint group, bool value) const {
        const size_t base = (value ? v_base : k_base).value();
        return base + size_t(row - start) * row_stride + size_t(group) * head_stride.value();
    }
};
static_assert(sizeof(HistoryTile) == 36);

struct PagedArgs {
    AttnArgs attn;
    uint arena_base, arena_stride, tokens;
    HistoryTile tile;
    uint initialize;
    float tau[PAGED_MAX_QUERIES];

    __device__ __forceinline__ float *arena(float *act, uint row) const {
        return act + arena_base - size_t(row) * arena_stride;
    }
};
static_assert(sizeof(PagedArgs) == 700 && alignof(PagedArgs) == 4);
static_assert(__builtin_offsetof(PagedArgs, tau) == 188);

struct MultiArgs {
    PagedArgs chunk;
    HistoryTile prefix;
    uint first, count, table_offset;
};
static_assert(sizeof(MultiArgs) == 748 && alignof(MultiArgs) == 4);
