#include "decode_common.h"
#include "verifier_prefix.h"

struct AttnPostArgs {
    uint out_off;
    int res_off;
    uint cs_off, convw_off, arena_stride, tokens;
};
static_assert(sizeof(AttnPostArgs) == 24);

// One channel owns its taps. The oldest arena is at the high end of the span.
template<bool Prefix>
__device__ __forceinline__ void attn_post_chunk(const AttnPostArgs &a, const uchar *PB,
                                               float *A, float *CS, VerifierPrefix prefix = {}) {
    const uint row = blockIdx.x * blockDim.x + threadIdx.x;
    float *h = CS + a.cs_off + row * 3;
    const float *w = (const float *) (PB + a.convw_off) + row * 4;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    for (uint remaining = a.tokens; remaining > 0; --remaining) {
        float *arena = A + (remaining - 1) * a.arena_stride;
        const float y = arena[a.out_off + row];
        const float conv = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * y;
        h0 = h1; h1 = h2; h2 = y;
        if constexpr (Prefix) {
            if (prefix && remaining == a.tokens) prefix.first(a.cs_off / 3 + row, y);
            if (a.tokens - remaining + 1 == prefix.keep) { h[0] = h0; h[1] = h1; h[2] = h2; }
        }
        float o = (y + conv) * 0.4472135954999579f;
        if (a.res_off >= 0) o += arena[a.res_off + row];
        arena[a.out_off + row] = o;
    }
    if (!Prefix || !prefix.keep) { h[0] = h0; h[1] = h1; h[2] = h2; }
}

INK_KERNEL(k_attn_post_chunk) {
    attn_post_chunk<false>(arg<AttnPostArgs>(packed_args), PB, A, CS);
}
INK_KERNEL(k_attn_post_chunk_prefix) {
    attn_post_chunk<true>(arg<AttnPostArgs>(packed_args), PB, A, CS, VerifierPrefix::read(packed_args));
}

INK_KERNEL(k_commit_conv_prefix) {
    const auto a = arg<uint4>(packed_args);
    const uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= a.x) return;
    const auto *original = reinterpret_cast<const float *>(uint64_t(a.y) | (uint64_t(a.z) << 32));
    const auto prefix = VerifierPrefix::read(packed_args);
    const auto *row0 = reinterpret_cast<const float *>(uint64_t(prefix.lo) | (uint64_t(prefix.hi) << 32));
    float *live = CS + c * 3;
    const float tail[3] = {live[0], live[1], live[2]};
    for (uint tap = 0; tap < 3; ++tap) {
        const uint src = prefix.keep + tap;
        live[tap] = src < 3 ? original[c * 3 + src]
                  : src < a.w ? row0[c] : tail[src - a.w];
    }
}
