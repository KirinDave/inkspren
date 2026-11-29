#pragma once

// Trailing words in the staged B1 embedding transfer, mirrored in whole_decode.rs.
struct WholeDecodeMeta {
    uint pos;
    float full_tau;
    struct Split { uint keys, key_span, count; } split[2];
};
static_assert(sizeof(WholeDecodeMeta) == 32);

__device__ inline const WholeDecodeMeta &whole_meta(uint lo, uint hi) {
    return *reinterpret_cast<const WholeDecodeMeta *>((uint64_t(hi) << 32) | lo);
}
