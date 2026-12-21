#pragma once
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdint.h>

namespace chonk_cold {
constexpr unsigned active = 8u, trace = 4u, cold_budget = 2u; // assign p5
struct policy {
    int ppm, percent, floor;
    bool turbo, verbose;
    bool preset = false;
    bool balanced = false;
    int minimum(int k) const { return turbo && k - 3 > floor ? k - 3 : floor; }
    int pack(int k) const { return ppm | (percent << 16) | (minimum(k) << 24); }
    float bias(float b) const {
        const float limit = turbo ? 0.03f : 0.05f;
        return ppm && b > limit ? limit : b;
    }
    // Live-calibrated RTX 3090 guard: on <12 GiB GPU MoE cache, RB=0.03 measured 0.006240 KLD (>0.005),
    // while M13 cold-only turbo measured 0.001588 KLD (<=0.005). Clamp bias to 0 on tight caches in balanced mode.
    float bias_for_cache(float b, uint64_t cache_bytes) const {
        constexpr uint64_t k_min_rb_cache = 12ULL << 30;
        if (balanced && cache_bytes > 0 && cache_bytes < k_min_rb_cache) {
            return 0.0f;
        }
        return bias(b);
    }
};

inline int units(const char * s, int scale, int limit) {
    if (!s || !*s) { return 0; }
    char * end = nullptr;
    const double x = std::strtod(s, &end) * scale;
    if (end == s || *end || !(x >= 1 && x <= limit + 1e-7)) { return 0; }
    const int i = int(x + 0.5);
    return std::fabs(x - i) < 1e-7 ? i : 0;
}

inline policy parse(const char * mode, const char * tau, const char * hmax, const char * kmin, const char * log) {
    const bool turbo = !mode || !std::strcmp(mode, "turbo");
    if (!turbo && std::strcmp(mode, "ludicrous")) { return {}; }
    const int p = units(tau, 1000000, 50000);
    const int h = units(hmax, 100, 100);
    const int k = units(kmin, 1, 10);
    if (!p || !h || k < 4) { return {}; }
    return {p, h, k, turbo, log && !std::strcmp(log, "1")};
}

inline policy resolve_profile(const char * mode, const char * tau, const char * hmax, const char * kmin, const char * log) {
    // Any explicit threshold selects the original router, including invalid partial configurations.
    if (mode && !tau && !hmax && !kmin &&
            (!std::strcmp(mode, "balanced") || !std::strcmp(mode, "turbo") || !std::strcmp(mode, "ludicrous"))) {
        const bool balanced = !std::strcmp(mode, "balanced");
        const bool turbo = balanced || !std::strcmp(mode, "turbo");
        policy cfg = parse(turbo ? "turbo" : "ludicrous", turbo ? "0.02" : "0.05", turbo ? "0.75" : "0.85", "4", log);
        cfg.preset = true;
        cfg.balanced = balanced;
        return cfg;
    }
    return parse(mode, tau, hmax, kmin, log);
}

inline const policy & routing_config() {
    static const policy cfg = resolve_profile(std::getenv("CHONK_COLD_POLICY"), std::getenv("LLAMA_CHONK_COLD_PRUNE_TAU"),
        std::getenv("LLAMA_CHONK_COLD_PRUNE_HMAX"), std::getenv("LLAMA_CHONK_COLD_PRUNE_KMIN"),
        std::getenv("LLAMA_CHONK_COLD_PRUNE_TRACE"));
    return cfg;
}

// One serial owner before slot reservation. req is zeroed by cache_assign.
// Restore all uses of an expert needed anywhere in this round.
#ifdef __CUDACC__
__host__ __device__
#endif
inline int rescue(int n, const int32_t * ids, int32_t * keep, int32_t * req) {
    for (int i = 0; i < n; ++i) {
        if (ids[i] >= 0 && keep[i]) { req[ids[i]] = 1; }
    }
    int saved = 0;
    for (int i = 0; i < n; ++i) {
        if (ids[i] < 0) { continue; }
        int32_t & state = req[ids[i]];
        if (state == 1) { keep[i] = 1; }
        else if (state == 0) { state = -1; ++saved; }
    }
    return saved;
}

#ifdef __CUDACC__
__device__ __forceinline__ float sum32(float x) {
#pragma unroll
    for (int d = 16; d; d >>= 1) { x += __shfl_xor_sync(0xffffffffu, x, d); }
    return x;
}

// Full warp. Lane j holds the unbiased weight for selected ID j, or zero for padding.
__device__ __forceinline__ bool retain(float w, bool hot, int k, int floor, float tau, float hmax, bool budget = false) {
    const int lane = threadIdx.x & 31;
    constexpr unsigned all = 0xffffffffu;
    const float sum = sum32(w);
    if (__any_sync(all, !(w >= 0 && w <= FLT_MAX)) || !(sum >= FLT_MIN && sum <= FLT_MAX)) { return true; }
    const float p = w / sum;
    const float h = sum32(p > 0 ? -p * logf(p) : 0.0f);
    if (!(h <= hmax * logf(float(k)))) { return true; }
    // Keep all hits and the two strongest misses, subject to the floor and shared rescue.
    if (budget) {
        const int target = __popc(__ballot_sync(all, lane < k && hot)) + 2;
        if (target >= k) { return true; }
        if (target > floor) { floor = target; }
    }
    const unsigned tail = __ballot_sync(all, lane < k && !hot && (budget || p < tau));
    if (__popc(tail) <= k - floor) { return !(tail & (1u << lane)); }

    // Drop smallest eligible weights first, breaking ties in favor of earlier router ranks.
    int smaller = 0;
    for (int j = 0; j < k; ++j) {
        const float other = __shfl_sync(all, w, j);
        smaller += (tail & (1u << j)) && (other < w || (other == w && j > lane));
    }
    return !(tail & (1u << lane)) || smaller >= k - floor;
}
#endif
} // namespace chonk_cold

#ifdef __CUDACC__
#include <cuda_runtime.h>
// probs [tokens,experts], slots [experts] (-1 cold), ids [tokens,k] unique valid top-k.
// weights [tokens,k] starts with normalized selected probabilities, keep starts all ones.
// One independent routing decision per row. Disabled calls leave both buffers intact.
cudaError_t sm86_cold_route(const float * probs, const int32_t * slots, const int32_t * ids,
    float * weights, int32_t * keep, int tokens, int experts, int k, int floor, float tau, float hmax,
    cudaStream_t stream);
#endif
