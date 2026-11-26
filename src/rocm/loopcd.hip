#include "decode_common.h"

struct HiddenArgs { uint offsets[2], reference, stride; float alpha; };
static_assert(sizeof(HiddenArgs) == 20);

INK_KERNEL(k_loopcd_reference) {
    const auto args = arg<HiddenArgs>(packed_args);
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint tap = blockIdx.y;
    const uint row = blockIdx.z * args.stride;
    if (i < E) A[row + args.reference + tap * E + i] = A[row + args.offsets[tap] + i];
}

INK_KERNEL(k_loopcd_hidden) {
    const auto args = arg<HiddenArgs>(packed_args);
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint tap = blockIdx.y;
    const uint row = blockIdx.z * args.stride;
    if (i < E) {
        const uint dest = row + args.offsets[tap] + i;
        const float strong = A[dest];
        const float weak = A[row + args.reference + tap * E + i];
        A[dest] = strong + args.alpha * (strong - weak);
    }
}
