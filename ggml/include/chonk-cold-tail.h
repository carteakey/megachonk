#pragma once

#include "sm86_cold_entropy_moe_router.cuh"
#include <climits>

namespace chonk_tail {
constexpr unsigned flag = 1u << 31; // cache_assign p5, together with chonk_cold::active
constexpr int scale = 10000000; // p7 low 24 bits, high byte is min_k

struct config {
    int threshold, min_k, max_m;
    bool applies(int64_t m) const { return threshold && m > 0 && (!max_m || m <= max_m); }
};

inline config parse(const char * threshold, const char * minimum, const char * limit, const char * prefill) {
    auto integer = [](const char * s, int lo, int hi, int fallback) {
        char * end = nullptr;
        const long v = s ? std::strtol(s, &end, 10) : -1;
        return s && end != s && !*end && v >= lo && v <= hi ? int(v) : fallback;
    };
    char * end = nullptr;
    const double tau = threshold ? std::strtod(threshold, &end) : 0;
    const int q = tau > 0 && tau <= 1 && !*end ? int(tau * scale + 0.5) : 0;
    return {q, integer(minimum, 1, 255, 6),
        prefill && !std::strcmp(prefill, "1") ? 0 : integer(limit, 0, INT_MAX, 32)};
}

inline config from_env() {
    return parse(std::getenv("CHONK_COLD_TAIL_THRESH"), std::getenv("CHONK_COLD_TAIL_MIN_K"),
        std::getenv("CHONK_COLD_TAIL_MAX_M"), std::getenv("CHONK_COLD_TAIL_PREFILL"));
}

#ifdef __CUDACC__
#define CHONK_TAIL_HD __host__ __device__ __forceinline__
#else
#define CHONK_TAIL_HD inline
#endif

// One owner per token. Negative IDs are pinned dual-bank hits. Invalid rows pass through unchanged.
CHONK_TAIL_HD void select(int k, const int32_t * ids, const int32_t * map, const float * w,
                          int32_t * keep, float tau, int min_k) {
    float sum = 0;
    bool valid = tau > 0 && min_k < k;
    for (int j = 0; j < k; ++j) {
        keep[j] = 1;
        valid &= w[j] >= 0 && w[j] <= FLT_MAX;
        sum += w[j];
    }
    if (!valid || !(sum > 0 && sum <= FLT_MAX)) { return; }

    // Remove the lightest eligible misses first. Break ties in favor of earlier ranks.
    const float cutoff = tau * sum;
    for (int count = k; count > min_k; --count) {
        int drop = -1;
        float least = cutoff;
        for (int j = 0; j < k; ++j) {
            if (keep[j] && ids[j] >= 0 && map[ids[j]] < 0 && w[j] < cutoff && w[j] <= least) {
                least = w[j];
                drop = j;
            }
        }
        if (drop < 0) { break; }
        keep[drop] = 0;
    }
    float mass = 0;
    for (int j = 0; j < k; ++j) { if (keep[j]) { mass += w[j]; } }
    if (!(mass > 0) || sum / mass > FLT_MAX) {
        for (int j = 0; j < k; ++j) { keep[j] = 1; }
    }
}

// The fill planner only sees this unique list. first[] starts at zero, pos[] indexes the copy plane.
CHONK_TAIL_HD int collect(int n_ids, const int32_t * s_ids, const int32_t * s_keep, const int32_t * map,
                          int32_t * s_slot, int32_t * s_first, int32_t * s_uniq, int32_t * s_pos, int32_t * s_mult) {
    int n = 0;
    for (int i = 0; i < n_ids; ++i) {
        if (s_keep[i] == 0) {
            continue;
        }
        const int32_t e = s_ids[i];
        if (e < 0) {
            continue;
        }
        if (s_first[e] == 0) {
            s_slot[e] = map[e];
            s_uniq[n] = e;
            s_pos[n]  = i;
            s_mult[n] = 1;
            s_first[e] = ++n;
        } else {
            s_mult[s_first[e] - 1]++;
        }
    }
    return n;
}

#undef CHONK_TAIL_HD
} // namespace chonk_tail
