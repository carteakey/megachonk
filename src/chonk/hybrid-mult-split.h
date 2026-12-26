#pragma once

// Lane 2 Deliverable 1: Multiplicity-Aware Hybrid CPU+PCIe RAM-Expert Split.
// Gated by CHONK_HYBRID_MULT_SPLIT=1 (default 0 = OFF, 100% bit-exact baseline).
//
// For multi-token decode/verify batches (n_tokens >= min_tokens, e.g. W=8..16 DFlash-2 verify),
// computes per-expert distinct-token multiplicity m(e) across the batch:
//   - RAM-resident misses with m(e) >= min_gpu_mult (default CHONK_HYBRID_MIN_GPU_MULT=3)
//     stream over PCIe 4.0 to GPU Tensor Cores (one H2D upload amortizes across >= 3 tokens).
//   - RAM-resident misses with m(e) < min_gpu_mult (m = 1..2, up to CHONK_HYBRID_CPU_CAP
//     experts/layer) route to the parallel CPU DDR5 worker pool so PCIe 4.0 and CPU DDR5
//     run concurrently without hitting either bandwidth wall.
//   - Non-RAM-resident misses (NVMe-only) or CPU-cap overflows stay on the GPU upload path.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

namespace chonk {

struct HybridMultConfig {
    bool    enabled      = false; // CHONK_HYBRID_MULT_SPLIT=1 (default 0)
    int32_t min_gpu_mult = 3;     // CHONK_HYBRID_MIN_GPU_MULT (default 3: m>=3 GPU, m=1..2 CPU)
    int32_t cpu_cap      = 8;     // CHONK_HYBRID_CPU_CAP (default 8 experts/layer)
    int32_t min_tokens   = 2;     // CHONK_HYBRID_MIN_TOKENS (default 2: multi-token decode/verify)

    static HybridMultConfig from_env() {
        HybridMultConfig cfg;
        const char * en = std::getenv("CHONK_HYBRID_MULT_SPLIT");
        if (en != nullptr && en[0] != '\0') {
            cfg.enabled = (std::strcmp(en, "1") == 0 ||
                           std::strcmp(en, "true") == 0 ||
                           std::strcmp(en, "TRUE") == 0 ||
                           std::strcmp(en, "on") == 0 ||
                           std::strcmp(en, "ON") == 0);
        }
        auto parse_clamped = [](const char * name, int32_t def, int32_t lo, int32_t hi) -> int32_t {
            const char * s = std::getenv(name);
            if (s == nullptr || s[0] == '\0') {
                return def;
            }
            char * end = nullptr;
            const long v = std::strtol(s, &end, 10);
            if (end == s || *end != '\0') {
                return def;
            }
            if (v < lo) { return lo; }
            if (v > hi) { return hi; }
            return int32_t(v);
        };
        cfg.min_gpu_mult = parse_clamped("CHONK_HYBRID_MIN_GPU_MULT", 3, 1, 64);
        cfg.cpu_cap      = parse_clamped("CHONK_HYBRID_CPU_CAP",      8, 0, 64);
        cfg.min_tokens   = parse_clamped("CHONK_HYBRID_MIN_TOKENS",   2, 1, 64);
        return cfg;
    }

    // Maximum multiplicity routed to CPU (< min_gpu_mult). 0 when min_gpu_mult <= 1.
    int32_t max_cpu_rows() const {
        return min_gpu_mult > 1 ? (min_gpu_mult - 1) : 0;
    }
};

struct HybridMultResult {
    bool                 engaged    = false;
    std::vector<int32_t> cpu_experts;
    std::vector<int32_t> gpu_experts;
    uint64_t             cpu_routed = 0;
    uint64_t             gpu_routed = 0;
};

// Compute distinct-token multiplicity m(e) for every expert in [0, n_expert).
// ids is row-major [n_tokens][n_used]. Duplicate selections of the same expert within
// a single token are counted once so m(e) is the exact number of tokens needing expert e.
inline void compute_expert_multiplicity(
        const int32_t * ids,
        int64_t         n_tokens,
        int32_t         n_used,
        int32_t         n_expert,
        std::vector<int32_t> & mult_out) {
    mult_out.assign(size_t(std::max<int32_t>(0, n_expert)), 0);
    if (ids == nullptr || n_tokens <= 0 || n_used <= 0 || n_expert <= 0) {
        return;
    }
    for (int64_t t = 0; t < n_tokens; ++t) {
        const int32_t * row = ids + t * n_used;
        for (int32_t j = 0; j < n_used; ++j) {
            const int32_t e = row[j];
            if (e < 0 || e >= n_expert) {
                continue;
            }
            bool dup = false;
            for (int32_t j2 = 0; j2 < j; ++j2) {
                if (row[j2] == e) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                ++mult_out[size_t(e)];
            }
        }
    }
}

// Partition a layer's missed experts into CPU DDR5 worker pool vs GPU PCIe stream.
// - When !cfg.enabled or n_tokens < cfg.min_tokens or cfg.cpu_cap <= 0 or cfg.min_gpu_mult <= 1:
//   returns engaged = false with all misses placed in gpu_experts (0 counters incremented).
// - When engaged:
//   - Non-RAM-resident misses (is_ram_resident && !is_ram_resident(e)) always go to gpu_experts.
//   - RAM-resident misses with m(e) >= cfg.min_gpu_mult go to gpu_experts (gpu_routed++).
//   - RAM-resident misses with 1 <= m(e) < cfg.min_gpu_mult are sorted by ascending m(e),
//     then ascending crf (if provided), then ascending expert id; up to min(cfg.cpu_cap, max_cpu_slots)
//     route to cpu_experts (cpu_routed++), and any overflow spills back to gpu_experts (gpu_routed++).
inline HybridMultResult hybrid_mult_split(
        const HybridMultConfig & cfg,
        const int32_t *          ids,
        int64_t                  n_tokens,
        int32_t                  n_used,
        int32_t                  n_expert,
        const std::vector<int32_t> & misses,
        int32_t                  max_cpu_slots = 64,
        const std::function<bool(int32_t)> & is_ram_resident = nullptr,
        const std::function<float(int32_t)> & crf_of = nullptr) {
    HybridMultResult res;
    if (misses.empty()) {
        return res;
    }
    if (!cfg.enabled || n_tokens < cfg.min_tokens || cfg.cpu_cap <= 0 || cfg.min_gpu_mult <= 1 || max_cpu_slots <= 0) {
        res.gpu_experts = misses;
        return res;
    }

    std::vector<int32_t> mult;
    compute_expert_multiplicity(ids, n_tokens, n_used, n_expert, mult);

    res.engaged = true;
    std::vector<int32_t> cpu_cand;
    cpu_cand.reserve(misses.size());
    res.gpu_experts.reserve(misses.size());

    for (int32_t e : misses) {
        if (e < 0 || e >= n_expert) {
            continue;
        }
        const bool ram_ok = !is_ram_resident || is_ram_resident(e);
        const int32_t m   = mult[size_t(e)];
        if (ram_ok && m > 0 && m < cfg.min_gpu_mult) {
            cpu_cand.push_back(e);
        } else {
            res.gpu_experts.push_back(e);
        }
    }

    std::sort(cpu_cand.begin(), cpu_cand.end(), [&](int32_t a, int32_t b) {
        const int32_t ma = mult[size_t(a)];
        const int32_t mb = mult[size_t(b)];
        if (ma != mb) {
            return ma < mb;
        }
        if (crf_of) {
            const float ca = crf_of(a);
            const float cb = crf_of(b);
            if (ca != cb) {
                return ca < cb;
            }
        }
        return a < b;
    });

    const size_t cap = size_t(std::min<int32_t>(cfg.cpu_cap, max_cpu_slots));
    const size_t n_take = std::min(cpu_cand.size(), cap);
    res.cpu_experts.assign(cpu_cand.begin(), cpu_cand.begin() + ptrdiff_t(n_take));
    for (size_t i = n_take; i < cpu_cand.size(); ++i) {
        res.gpu_experts.push_back(cpu_cand[i]);
    }

    res.cpu_routed = uint64_t(res.cpu_experts.size());
    res.gpu_routed = uint64_t(res.gpu_experts.size());
    return res;
}

} // namespace chonk
