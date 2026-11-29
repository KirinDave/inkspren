#include "dense_dequant.h"

__device__ __forceinline__ float affine(const float* weights, const float* input, unsigned width) {
    float v = weights[width];
    for (unsigned i = 0; i < width; ++i) v += weights[i] * input[i];
    return v;
}

extern "C" __global__ void k_policy_eval(const float* weights, const float* input,
                                           float* scores, unsigned inputs, unsigned rules,
                                           unsigned gates, unsigned outputs) {
    extern __shared__ float scratch[];
    float* matches = scratch;
    float* joined = matches + rules;
    float* values = joined + rules + inputs;
    const float* priorities = weights + size_t(rules) * (inputs + 1);
    const float* products = priorities + size_t(rules) * (rules + 1);
    const float* readout = products + size_t(gates) * (rules + inputs + 1);
    const unsigned lane = threadIdx.x;
    for (unsigned r = lane; r < rules; r += blockDim.x)
        matches[r] = fmaxf(0.0f, affine(weights + size_t(r) * (inputs + 1), input, inputs));
    __syncthreads();
    for (unsigned r = lane; r < rules; r += blockDim.x)
        joined[r] = fmaxf(0.0f, affine(priorities + size_t(r) * (rules + 1), matches, rules));
    for (unsigned i = lane; i < inputs; i += blockDim.x) joined[rules + i] = input[i];
    __syncthreads();
    for (unsigned r = lane; r < gates; r += blockDim.x)
        values[r] = fmaxf(0.0f, affine(products + size_t(r) * (rules + inputs + 1), joined, rules + inputs));
    __syncthreads();
    for (unsigned i = lane; i < outputs; i += blockDim.x)
        scores[i] = affine(readout + size_t(i) * (gates + 1), values, gates);
}

__device__ __forceinline__ void load_lane(const ink_quant::block_q4_K& b, unsigned lane, float* out) {
    ink_quant::load_q4k_lane(b, lane, out);
}

__device__ __forceinline__ void load_lane(const ink_quant::block_q5_K& b, unsigned lane, float* out) {
    ink_quant::load_q5k_lane(b, lane, out);
}

__device__ __forceinline__ void load_lane(const ink_quant::block_q6_K& b, unsigned lane, float* out) {
    const unsigned half = lane / 16, column = 2 * (lane % 16);
    const float d = __half2float(b.d);
    for (unsigned group = 0; group < 4; ++group) {
        const float scale = d * b.scales[8 * half + 2 * group + column / 16];
        for (unsigned i = column; i < column + 2; ++i) {
            const unsigned low = b.ql[64 * half + 32 * (group & 1) + i] >> (4 * (group / 2));
            const unsigned high = b.qh[32 * half + i] >> (2 * group);
            const int q = int((low & 15u) | ((high & 3u) << 4)) - 32;
            out[128 * half + 32 * group + i] = scale * q;
        }
    }
}

template<typename Block>
__device__ __forceinline__ void directions(const Block* packed, float* result, unsigned embed, float* row) {
    const unsigned lane = threadIdx.x;
    const unsigned blocks = embed / 256;
    const unsigned r = blockIdx.x;
    float* partial = row + embed;
    for (unsigned i = 0; i < blocks; ++i)
        load_lane(packed[size_t(r) * blocks + i], lane, row + i * 256);
    __syncthreads();
    float sum = 0.0f;
    for (unsigned i = lane; i < embed; i += 32) sum += row[i] * row[i];
    partial[lane] = sum;
    __syncthreads();
    for (unsigned stride = 16; stride; stride >>= 1) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(partial[0] / embed);
    for (unsigned i = lane; i < embed; i += 32) result[size_t(r) * embed + i] = row[i] * inv_rms;
}

extern "C" __global__ void k_policy_q4_directions(const ink_quant::block_q4_K* packed, float* result, unsigned embed) {
    extern __shared__ float scratch[];
    directions(packed, result, embed, scratch);
}

extern "C" __global__ void k_policy_q5_directions(const ink_quant::block_q5_K* packed, float* result, unsigned embed) {
    extern __shared__ float scratch[];
    directions(packed, result, embed, scratch);
}

extern "C" __global__ void k_policy_q6_directions(const ink_quant::block_q6_K* packed, float* result, unsigned embed) {
    extern __shared__ float scratch[];
    directions(packed, result, embed, scratch);
}

extern "C" __global__ void k_policy_verify(const float* logits, unsigned* verdict,
                                             unsigned count, unsigned winner) {
    __shared__ unsigned invalid;
    if (threadIdx.x == 0) invalid = 0;
    __syncthreads();
    const float best = logits[winner];
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
        if (!isfinite(logits[i]) || (i != winner && logits[i] >= best)) {
            atomicOr(&invalid, 1u);
            break;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) *verdict = invalid;
}

extern "C" __global__ void k_policy_residual(const float* scores, const float* directions,
                                               float* residual, unsigned embed, unsigned start,
                                               unsigned width) {
    __shared__ float scale;
    if (threadIdx.x == 0) {
        float norm = 0.0f;
        for (unsigned i = 0; i < embed; ++i) norm += residual[i] * residual[i];
        scale = 16.0f * sqrtf(norm / embed);
    }
    __syncthreads();
    for (unsigned i = threadIdx.x; i < embed; i += blockDim.x) {
        float direction = 0.0f;
        for (unsigned category = 0; category < width; ++category)
            direction += scores[start + category] * directions[size_t(category) * embed + i];
        residual[i] += scale * direction;
    }
}
