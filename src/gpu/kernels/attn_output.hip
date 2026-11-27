#include "decode_common.h"

struct AttnPostArgs {
    uint out_off;
    int res_off;
    uint cs_off, convw_off, arena_stride, tokens;
};
static_assert(sizeof(AttnPostArgs) == 24);

// One channel owns its taps. The oldest arena is at the high end of the span.
INK_KERNEL(k_attn_post_chunk) {
    const auto a = arg<AttnPostArgs>(packed_args);
    const uint row = blockIdx.x * blockDim.x + threadIdx.x;
    float *h = CS + a.cs_off + row * 3;
    const float *w = (const float *) (PB + a.convw_off) + row * 4;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    for (uint remaining = a.tokens; remaining > 0; --remaining) {
        float *arena = A + (remaining - 1) * a.arena_stride;
        const float y = arena[a.out_off + row];
        const float conv = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * y;
        h0 = h1; h1 = h2; h2 = y;
        float o = (y + conv) * 0.4472135954999579f;
        if (a.res_off >= 0) o += arena[a.res_off + row];
        arena[a.out_off + row] = o;
    }
    h[0] = h0; h[1] = h1; h[2] = h2;
}
