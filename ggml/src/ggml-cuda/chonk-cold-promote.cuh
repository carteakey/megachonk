#pragma once

#include <stdint.h>

// One producer per route index. Publish the sparse queue at the block barrier.
// cache_assign then deduplicates and reserves slots before either bank is filled.
struct chonk_cold_promotions {
    int32_t * ids;
    const int32_t * map;
    const float * crf;
    float threshold;

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__MUSACC__)
    __host__ __device__
#endif
    void enqueue(int i, int32_t e) const {
        ids[i] = e >= 0 && map[e] < 0 && crf[e] > 1.f && crf[e] >= threshold ? e : -1;
    }

    // Give demand fills four CRF half-lives before speculative replacement.
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__MUSACC__)
    __host__ __device__
#endif
    static bool admit(int64_t age, float victim, float incoming) {
        return age >= 512 && victim < incoming;
    }
};
