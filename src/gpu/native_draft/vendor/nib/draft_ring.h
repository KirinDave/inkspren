#pragma once

#include <algorithm>
#include <array>

namespace inkling::detail {
struct RingSpan {
    int slot;
    int rows;
};

// The last `trial` physical slots at this frontier are overwritten by the
// next proposal. Do not save these speculative or no-longer-visible rows.
constexpr auto committed_spans(int pos, int capacity, int trial) {
    const int rows = std::min(pos, capacity - trial);
    const int start = (pos - rows) % capacity;
    const int first = std::min(rows, capacity - start);
    return std::array{RingSpan{start, first}, RingSpan{0, rows - first}};
}
}
