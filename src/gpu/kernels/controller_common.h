#pragma once
#include "decode_common.h"

struct CtrlJob { uint u_off, m_off, d_off, out_off, gain_off, forget_off, res_out, ss_off; int norm_w; uint ctr; };
struct CtrlArgs { uint nC; uint tstride; uint pad1, pad2; CtrlJob job[4]; };

static_assert(sizeof(CtrlArgs) == 176);

__device__ __forceinline__ float ctrl_q8_dot8(const uchar *base, uint ch, uint p,
                                              const float (&g)[8]) {
    const auto *blk = reinterpret_cast<const ink_quant::block_q8_0 *>(
        base + size_t(ch) * 68u + (p >> 2) * 34u);
    const float d = __half2float(blk->d);
    int8_t q[8];
    ink_memcpy(q, blk->qs + (p & 3u) * 8u, 8);
    const float acc = q[0] * g[0] + q[1] * g[1] + q[2] * g[2] + q[3] * g[3]
                    + q[4] * g[4] + q[5] * g[5] + q[6] * g[6] + q[7] * g[7];
    return acc * d;
}
