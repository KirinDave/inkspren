#pragma once

constexpr uint VERIFY_JOURNAL_SLOTS = 5u;

struct VerifierPrefix {
    uint lo, hi, keep;

    __device__ __forceinline__ static VerifierPrefix read(const ArgPack &pack) {
        VerifierPrefix out;
        static_assert(sizeof(out) == 12);
        ink_memcpy(&out, pack.bytes + 1008, sizeof(out));
        return out;
    }
    __device__ __forceinline__ explicit operator bool() const {
        return lo != 0 || hi != 0;
    }
    __device__ __forceinline__ void record(uint channel, uint row, float raw) const {
        auto *out = reinterpret_cast<float *>(uint64_t(lo) | (uint64_t(hi) << 32));
        out[channel * VERIFY_JOURNAL_SLOTS + row] = raw;
    }
};
