#pragma once
#include "routed_q8.h"

namespace ink_routed_q4 {
struct ActivationGroup { ink_routed_gu::Q8Group values; int32_t sum; };
static_assert(sizeof(ActivationGroup) == 40 && sizeof(ink_routed_gu::Tile) == 12);

// Compact perm and sparse each admit tokens*TOPK; the busy threshold of eight
// bounds ceil(count/16) tiles by tokens. All regions are word-aligned.
struct Scratch {
    uint32_t *base;
    uint32_t tokens;
    __device__ uint32_t *total() const { return base; }
    __device__ uint32_t *perm() const { return base + 2; }
    __device__ uint32_t *sparse() const { return perm() + tokens * TOPK; }
    __device__ ink_routed_gu::Tile *tiles() const {
        return reinterpret_cast<ink_routed_gu::Tile *>(sparse() + tokens * TOPK);
    }
    __device__ ActivationGroup *quant() const { return reinterpret_cast<ActivationGroup *>(tiles() + tokens); }
};
} // namespace ink_routed_q4
