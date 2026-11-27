#include "kv8.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <random>

int main() {
    using namespace ink_kv8;
    for (unsigned code = 0; code <= 255; ++code) {
        const float boundary = scale(code) * 126;
        assert(scale_code(boundary) == code);
        assert(scale_code(std::nextafter(boundary, INFINITY)) == std::min(255u, code + 1));
    }
    assert(scale_code(0) == 0);
    assert(scale_code(std::numeric_limits<float>::denorm_min()) == 0);
    assert(scale_code(std::numeric_limits<float>::max()) == 255);
    std::mt19937 gen(177);
    std::uniform_real_distribution<float> unit(-1., 1.);
    for (unsigned repeat = 0; repeat < 2048; ++repeat) {
        std::array<float, 128> src{};
        const float magn = repeat == 0 ? 0.0f : std::ldexp(1.0f, int(repeat % 39) - 22);
        for (float &x : src) x = unit(gen) * magn;
        const float max_abs = std::abs(*std::max_element(src.begin(), src.end(), [](float a, float b) {
            return std::abs(a) < std::abs(b);
        }));
        unsigned expected_code = 0;
        auto expected_scale = [&] { return std::ldexp(double(8 + expected_code % 8), int(expected_code / 8) - 20); };
        while (expected_code < 255 && expected_scale() * 126 < max_abs) ++expected_code;
        const unsigned code = scale_code(max_abs);
        assert(code == expected_code && scale(code) == expected_scale());
        std::array<signed char, 128> enc{};
        for (unsigned i = 0; i < src.size(); ++i) {
            const int bit = i < 8 ? int((expected_code >> (7-i)) & 1) : 0;
            const int stride = i < 8 ? 2 : 1;
            const float scaled = src[i] / float(expected_scale());
            const float x = i < 8 ? scaled - float(bit) : scaled;
            int expected = 0;
            double best = INFINITY;
            for (int n = -127; n <= 127; ++n) {
                if ((n - bit) % stride) continue;
                const double error = std::abs(double(x) - (n - bit));
                if (error < best || (error == best && ((n - bit) / stride) % 2 == 0)) {
                    best = error;
                    expected = n;
                }
            }
            enc[i] = quant(src[i], scale(code), code, i);
            assert(enc[i] == expected);
        }
        assert(stored_code(enc.data()) == code);
    }
    for (float y : {-127.5f, -3.5f, -2.5f, -1.0f, 0.0f, 1.0f, 2.5f, 3.5f, 127.5f}) {
        const int even = quant(y, 1, 0, 0), odd = quant(y, 1, 128, 0);
        assert(even >= -126 && even <= 126 && even % 2 == 0);
        assert(odd >= -127 && odd <= 127 && odd % 2 != 0);
    }
}
