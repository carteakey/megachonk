#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define CHONK_DSA_HD __host__ __device__
#else
#define CHONK_DSA_HD
#endif

namespace chonk_dsa {

CHONK_DSA_HD inline uint32_t ordered(uint32_t bits) {
    return bits ^ ((0u - (bits >> 31)) | 0x80000000u);
}

struct boundary {
    uint32_t key;
    int rank;
};

// Each thread owns a descending group of eight (last pass four) bins.
struct digit {
    int shift, bins;
    uint32_t mask;

    CHONK_DSA_HD explicit digit(int pass) :
        shift(pass == 0 ? 21 : pass == 1 ? 10 : 0),
        bins(pass == 2 ? 1024 : 2048),
        mask(~((uint32_t(bins - 1) << shift) | ((1u << shift) - 1))) {}

    CHONK_DSA_HD bool matches(uint32_t key, uint32_t prefix) const {
        return (key & mask) == prefix;
    }

    CHONK_DSA_HD int bin(uint32_t key) const {
        return (key >> shift) & (bins - 1);
    }

    CHONK_DSA_HD int count(const int * hist, int tid) const {
        int total = 0;
        for (int i = 0; i < bins/256; ++i) {
            total += hist[bins - 1 - tid*(bins/256) - i];
        }
        return total;
    }

    CHONK_DSA_HD boundary select(const int * hist, int tid, boundary b, int before) const {
        int i = bins - 1 - tid*(bins/256);
        b.rank -= before;
        while (hist[i] < b.rank) {
            b.rank -= hist[i--];
        }
        b.key |= uint32_t(i) << shift;
        return b;
    }
};

CHONK_DSA_HD inline int warp_span(int n) {
    return ((n + 255)/256)*32;
}

} // namespace chonk_dsa

#undef CHONK_DSA_HD
