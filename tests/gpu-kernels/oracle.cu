#include "paged_attention.hip"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#if defined(__HIPCC__)
#define GPU_API(name) hip##name
#else
#define GPU_API(name) cuda##name
#endif

namespace {
void gpu_check(GPU_API(Error_t) code, const char *expr) {
    if (code == GPU_API(Success)) return;
    std::fprintf(stderr, "%s: %s\n", expr, GPU_API(GetErrorString)(code));
    std::exit(1);
}
#define GPU(expr) gpu_check(GPU_API(expr), #expr)

template <typename T> struct DeviceBuffer {
    T *data = nullptr;
    explicit DeviceBuffer(size_t count) {
        GPU(Malloc(reinterpret_cast<void **>(&data), count * sizeof(T)));
    }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    ~DeviceBuffer() { GPU(Free(data)); }
    void put(const T *src, size_t n) {
        GPU(Memcpy(data, src, n * sizeof(T), GPU_API(MemcpyHostToDevice)));
    }
    void get(T *dst, size_t n) {
        GPU(Memcpy(dst, data, n * sizeof(T), GPU_API(MemcpyDeviceToHost)));
    }
};

template <typename T> ArgPack args(const T &x) {
    static_assert(sizeof(x) <= sizeof(ArgPack));
    ArgPack pack{};
    std::memcpy(pack.bytes, &x, sizeof(x));
    return pack;
}

__host__ __device__ int a_value(int row, int k, int tile) {
    return ((row * 29 + k * 11 + tile * 7) % 31) - 15;
}
__host__ __device__ int b_value(int k, int col, int tile) {
    return ((k * 13 + col * 19 + tile * 23) % 27) - 13;
}
__host__ __device__ int seed(int row, int col) { return 41 * row - 29 * col; }

__global__ void tensor_oracle(float *fp, int *integer) {
    const int lane = threadIdx.x, col = lane % 16;
    F32x8 c{};
    I32x8 ic{};
    for (int i = 0; i < 8; ++i) {
        const int row = 8 * (lane / 16) + i;
        c[i] = float(seed(row, col)) / 32;
        ic[i] = seed(row, col);
    }
    for (int tile = 0; tile < 3; ++tile) {
        F16x8 a, b;
        uint32_t packed_a[2]{}, packed_b[2]{};
        for (int i = 0; i < 8; ++i) {
            const int k = (lane / 16) * 8 + i;
            a[i] = ink_to_f16(float(a_value(col, k, tile)) / 8);
            b[i] = ink_to_f16(float(b_value(k, col, tile)) / 16);
            packed_a[i / 4] |= uint32_t(uint8_t(a_value(col, k, tile))) << (8 * (i % 4));
            packed_b[i / 4] |= uint32_t(uint8_t(b_value(k, col, tile))) << (8 * (i % 4));
        }
        const I32x2 ia{int32_t(packed_a[0]), int32_t(packed_a[1])};
        const I32x2 ib{int32_t(packed_b[0]), int32_t(packed_b[1])};
        c = ink_wmma_f32_16x16x16_f16(a, b, c);
        ic = ink_wmma_i32_16x16x16_s8(ia, ib, ic);
    }
    for (int i = 0; i < 8; ++i) {
        const int at = (8 * (lane / 16) + i) * 16 + col;
        fp[at] = c[i];
        integer[at] = ic[i];
    }
}

void check_tensor() {
    DeviceBuffer<float> fp(256);
    DeviceBuffer<int> integer(256);
    tensor_oracle<<<1, 32>>>(fp.data, integer.data);
    GPU(GetLastError());
    float actual[256];
    int actual_i[256];
    fp.get(actual, 256);
    integer.get(actual_i, 256);
    for (int m = 0; m < 16; ++m) for (int n = 0; n < 16; ++n) {
        int dot = 0;
        for (int tile = 0; tile < 3; ++tile) for (int k = 0; k < 16; ++k)
            dot += a_value(m, k, tile) * b_value(k, n, tile);
        const auto want = float(4 * seed(m, n) + dot) / 128;
        if (actual[m * 16 + n] != want || actual_i[m * 16 + n] != seed(m, n) + dot) {
            std::fprintf(stderr, "tensor [%d,%d] got %.9g/%d expected %.9g/%d\n", m, n,
                         actual[m * 16 + n], actual_i[m * 16 + n], want, seed(m, n) + dot);
            std::exit(1);
        }
    }
    std::puts("FP16 and signed-byte 16x16x16: exact 256 outputs each with initial C and repeated K tiles");
}

#ifdef INK_KV8
constexpr uint VecWords = HD / 2;
#else
constexpr uint VecWords = HD;
#endif
constexpr uint Prefix = 37, Pitch = 64, Resident = PAGED_ROWS, Spilled = 23;
constexpr uint SpillStart = Prefix + Resident, Pos = SpillStart + Spilled;
constexpr uint Q = 0, K = Q + NH * HD, V = K + NKV * HD, R = V + NKV * HD;
constexpr uint Sink = R + NH * NREL, Gate = Sink + NH, Out = Gate + NH * HD;
constexpr uint Part = Out + NH * HD, ArenaWords = Part + PAGED_STATE_WORDS;
constexpr uint QClip = 0, RelClip = QClip + NH * HD, Basis = RelClip + NH * NREL;

int code(uint row, uint group, uint d, bool value) {
    int q = int((row * 43 + group * 17 + d * 59 + (value ? 87 : 0)) % 125) - 62;
#ifdef INK_KV8
    // In-band scale code 104: 8 * 2^-7 = 1/16. Only the first 8 bytes carry bits.
    if (d < 8) q = (q & ~1) | ((104 >> (7 - d)) & 1);
#endif
    return q;
}

float sample(uint row, uint g, uint d, bool value) {
    return float(code(row, g, d, value)) * 0.0625f;
}

void encode(half *p, uint row, uint g, bool value) {
    for (uint d = 0; d < HD; ++d) {
#ifdef INK_KV8
        reinterpret_cast<signed char *>(p)[d] = static_cast<signed char>(code(row, g, d, value));
#else
        p[d] = __float2half_rn(sample(row, g, d, value));
#endif
    }
}

std::vector<half> history(uint start, uint rows, bool prefix) {
    std::vector<half> page(2 * NKV * VecWords * (prefix ? Pitch : rows));
    for (uint row = 0; row < rows; ++row) for (uint g = 0; g < NKV; ++g) {
        for (uint v = 0; v < 2; ++v) {
            const uint i = prefix ? (v * NKV * Pitch + g * Pitch + row) * VecWords
                                  : (row * 2 * NKV + v * NKV + g) * VecWords;
            encode(page.data() + i, start + row, g, v != 0);
        }
    }
    return page;
}

std::vector<float> arena() {
    std::vector<float> a(ArenaWords, -987.f);
    for (uint h = 0; h < NH; ++h) {
        a[Sink + h] = float(h + 1) * 0.025f;
        for (uint d = 0; d < HD; ++d) {
            a[Q + h * HD + d] = float(int((h * 23 + d * 11) % 47) - 23) * 0.03125f;
            a[Gate + h * HD + d] = float(int((h * 7 + d * 13) % 17) - 8) * 0.125f;
        }
        for (uint i = 0; i < NREL; ++i) a[R + h * NREL + i] = 0;
        a[R + h * NREL] = 0.125f * float(1 + h % 5);
    }
    for (uint g = 0; g < NKV; ++g) for (uint d = 0; d < HD; ++d) {
        a[K + g * HD + d] = sample(Pos, g, d, false);
        a[V + g * HD + d] = sample(Pos, g, d, true);
    }
    return a;
}

std::vector<float> coefficients() {
    std::vector<float> pb(Basis + EXT * NREL, 0);
    std::fill(pb.begin(), pb.begin() + Basis, 1.f);
    for (uint d = 0; d < EXT; ++d) pb[Basis + d * NREL] = float(int(d % 11) - 5) * 0.125f;
    return pb;
}

void check_paged() {
    const auto prefix = history(0, Prefix, true);
    const auto resident = history(Prefix, Resident, false);
    const auto spilled = history(SpillStart, Spilled, false);
    const auto input = arena();
    const auto coeff = coefficients();
    DeviceBuffer<half> prefix_gpu(prefix.size()), resident_gpu(resident.size()), stage(resident.size());
    DeviceBuffer<float> data(input.size()), pb(coeff.size()), scratch(2 * PAGED_STATE_WORDS);
    DeviceBuffer<uint64_t> table(1);
    prefix_gpu.put(prefix.data(), prefix.size());
    resident_gpu.put(resident.data(), resident.size());
    data.put(input.data(), input.size());
    pb.put(coeff.data(), coeff.size());
    auto *params = reinterpret_cast<const uchar *>(pb.data);
    MultiArgs rows{};
    rows.count = 2;
    rows.prefix = {0, Prefix, {0, 0}, {NKV * Pitch * VecWords, 0}, VecWords, {Pitch * VecWords, 0}};
    auto &p = rows.chunk;
    auto &a = p.attn;
    p.tokens = 1;
    p.tau[0] = 0.875f;
    a.pos = Pos; a.istr = VecWords;
    a.q_off = Q; a.k_off = K; a.v_off = V; a.r_off = R; a.sink_off = Sink;
    a.gate_off = Gate; a.out_off = Out; a.part_off = Part;
    a.qclip_w = QClip * sizeof(float); a.relclip_w = RelClip * sizeof(float);
    a.relbias_w = Basis * sizeof(float); a.lastbias = 0.75f;
    k_paged_publish<<<1, 1>>>(resident_gpu.data, table.data, 0);
    GPU(GetLastError());
    k_paged_attn_pages<<<dim3(rows.count, PAGED_SPLITS, NKV), HD>>>(
        params, data.data, prefix_gpu.data, nullptr, table.data, scratch.data, args(rows));
    GPU(GetLastError());
    k_paged_attn_merge<<<NH * PAGED_SPLITS, HD>>>(data.data, scratch.data, args(rows));
    GPU(GetLastError());

    // This ragged range has no device owner before the explicit stage copy.
    stage.put(spilled.data(), spilled.size());
    p.tile = {SpillStart, Spilled, {0, 0}, {NKV * VecWords, 0}, 2 * NKV * VecWords, {VecWords, 0}};
    k_paged_attn_history<<<dim3(1, PAGED_SPLITS, NKV), HD>>>(
        nullptr, params, data.data, stage.data, nullptr, nullptr, args(p));
    GPU(GetLastError());
    k_paged_attn_current<<<dim3(1, PAGED_SPLITS, NKV), HD>>>(
        nullptr, params, data.data, nullptr, nullptr, nullptr, args(p));
    GPU(GetLastError());
    k_paged_attn_finish<<<NH, HD>>>(nullptr, params, data.data, nullptr, nullptr, nullptr, args(p));
    GPU(GetLastError());
    std::vector<float> output(input.size());
    data.get(output.data(), output.size());

    double max_error = 0;
    for (uint h = 0; h < NH; ++h) {
        const uint g = h / 3;
        double sum = 1; // One sink at logit 0, V=0.
        double weighted[HD]{};
        for (uint row = 0; row <= Pos; ++row) {
            double dot = 0;
            for (uint d = 0; d < HD; ++d) dot += input[Q + h * HD + d] * sample(row, g, d, false);
            const uint dist = Pos - row;
            const double bias = dist < EXT ? input[R + h * NREL] * coeff[Basis + dist * NREL] : 0;
            // Apply the full diagonal bias after summing the four lane contributions.
            const double score = p.tau[0] * (dot / std::sqrt(double(HD)) + bias) - input[Sink + h]
                               + (row == Pos ? a.lastbias : 0);
            const double weight = std::exp(score);
            sum += weight;
            for (uint d = 0; d < HD; ++d) weighted[d] += weight * sample(row, g, d, true);
        }
        for (uint d = 0; d < HD; ++d) {
            const double gate = 1 / (1 + std::exp(-double(input[Gate + h * HD + d])));
            const double expected = weighted[d] * gate / sum;
            const double error = std::abs(expected - output[Out + h * HD + d]);
            if (!(error < 4e-5)) {
                std::fprintf(stderr, "paged [%u,%u] got %.8g expected %.8g\n", h, d,
                             output[Out + h * HD + d], expected);
                std::exit(1);
            }
            max_error = std::max(max_error, error);
        }
    }
    std::printf("paged scalar: %u history + 1 current, %u-byte K/V row, %d outputs; max abs %.3g\n",
                Pos, 4 * NKV * VecWords, NH * HD, max_error);
}
} // namespace

int main() {
    check_tensor();
    check_paged();
}
