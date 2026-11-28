#include "cuda_routed_s8.h"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

namespace {
using ink_routed_s8::Layout;
using ink_routed_s8::active_column;
constexpr int rows = 16, block = 32;
constexpr std::array<int, 6> source_counts{1, 7, 8, 15, 16, 32};
using Weights = std::array<std::array<int32_t, block>, rows>;
using Activations = std::array<std::array<int32_t, block>, 2 * rows>;

int32_t sign_extend(uint32_t x) { return x < 128 ? int32_t(x) : int32_t(x) - 256; }

template <typename Row>
uint32_t pack(const Row &row, uint32_t word) {
    uint32_t bits{};
    for (uint32_t i = 0; i < 4; ++i) bits |= uint32_t(uint8_t(row[word * 4 + i])) << (i * 8);
    return bits;
}

int32_t dot_word(uint32_t a, uint32_t b) {
    int32_t sum{};
    for (int i = 0; i < 4; ++i) {
        sum += sign_extend(a & 255) * sign_extend(b & 255);
        a >>= 8;
        b >>= 8;
    }
    return sum;
}

// Evaluate register ownership as specified by the PTX ABI, independently of
// caller coordinates: input registers are A[half][4*group+k], B[half][...];
// outputs are two adjacent columns in each of two rows per instruction.
template <uint32_t Tiles>
void check(const Weights &w, const Activations &x, uint32_t count,
           uint32_t step_count, bool gu, bool reverse) {
    const uint32_t slots = Tiles * rows;
    std::array<uint32_t, 2 * rows> perm{};
    for (uint32_t col = 0; col < slots; ++col) perm[col] = reverse ? slots - col - 1 : col;
    constexpr float sentinel = -12345.5f;
    std::array<std::array<float, rows>, 2 * rows> out;
    for (auto &row : out) row.fill(sentinel);
    for (uint32_t tile = 0; tile < Tiles; ++tile) {
        std::array<std::array<float, 8>, 32> sums{};
        for (uint32_t first = 0; first < 2; first += step_count) {
            std::array<std::array<int32_t, 8>, 32> acc{};
            for (uint32_t step = first; step < first + step_count; ++step) {
                uint32_t a[2][32]{}, b[2][32]{};
                for (uint32_t lane = 0; lane < 32; ++lane) {
                    const Layout loc{lane};
                    for (uint32_t h = 0; h < 2; ++h) {
                        const auto token = loc.b_column(h);
                        const auto word = 4 * step + loc.k_word();
                        a[h][lane] = pack(w[loc.row(h)], word);
                        if (active_column<Tiles>(count, token)) b[h][lane] = pack(x[perm[tile * rows + token]], word);
                    }
                }
                for (uint32_t thread = 0; thread < 32; ++thread) {
                    for (uint32_t side = 0; side < 2; ++side) {
                        for (uint32_t half = 0; half < 2; ++half) for (uint32_t i = 0; i < 2; ++i) {
                            for (uint32_t k = 0; k < 4; ++k) {
                                const auto ap = a[half][thread / 4 * 4 + k];
                                const auto bp = b[side][((thread % 4) * 2 + i) * 4 + k];
                                acc[thread][side * 4 + half * 2 + i] += dot_word(ap, bp);
                            }
                        }
                    }
                }
            }
            for (uint32_t lane = 0; lane < 32; ++lane) {
                const Layout loc{lane};
                for (uint32_t cell = 0; cell < 8; ++cell) {
                    const auto col = loc.c_column(cell);
                    if (!active_column<Tiles>(count, col)) continue;
                    const auto assignment = perm[tile * rows + col];
                    const float dw = float(1 + loc.c_row(cell) + first) / 19.0f;
                    const float dx = float(assignment) / 250.0f;
                    const float dot = float(acc[lane][cell]);
                    auto &dst = sums[lane][cell];
                    dst = gu ? std::fma(dw * dx, dot, dst) : dst + (dot * dw) * dx;
                }
            }
        }
        for (uint32_t lane = 0; lane < 32; ++lane) {
            const Layout loc{lane};
            for (uint32_t cell = 0; cell < 8; ++cell) {
                const auto col = loc.c_column(cell);
                assert(loc.token(loc.c_token_slot(cell)) == col);
                if (!active_column<Tiles>(count, col)) continue;
                auto &value = out[perm[tile * rows + col]][loc.c_row(cell)];
                assert(value == sentinel);
                value = sums[lane][cell];
            }
        }
    }
    for (uint32_t col = 0; col < slots; ++col) {
        const auto assignment = perm[col];
        for (uint32_t row = 0; row < rows; ++row) {
            float expected = sentinel;
            if (col < count) {
                expected = 0;
                for (uint32_t first = 0; first < 2; first += step_count) {
                    int32_t dot = 0;
                    for (uint32_t k = first * 16; k < (first + step_count) * 16; ++k)
                        dot += w[row][k] * x[assignment][k];
                    const float dw = float(1 + row + first) / 19.0f;
                    const float dx = float(assignment) / 250.0f;
                    expected = gu ? std::fma(dw * dx, float(dot), expected) : expected + (float(dot) * dw) * dx;
                }
            }
            assert(out[assignment][row] == expected);
        }
    }
}
} // namespace

int main() {
    Weights w;
    Activations x;
    for (uint32_t row = 0; row < w.size(); ++row) for (uint32_t k = 0; k < block; ++k)
        w[row][k] = int32_t((row * 67 + k * 31 + k * row) % 256) - 128;
    for (uint32_t col = 0; col < x.size(); ++col) for (uint32_t k = 0; k < block; ++k)
        x[col][k] = int32_t((col * 71 + k * 13 + k * col) % 255) - 127;
    for (const auto n : source_counts) for (const auto scale_width : {1, 2}) {
        for (bool gu : {false, true}) for (bool reverse : {false, true}) {
            if (n <= rows) check<1>(w, x, n, scale_width, gu, reverse);
            else check<2>(w, x, n, scale_width, gu, reverse);
        }
    }
    std::puts("48 packed MMA fragment cases: signed operands, K16/K32, N16 masks and N32 pairs exact");
}
