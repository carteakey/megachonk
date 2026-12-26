#pragma once

// Wave D2: LuckySpec CoPrune-Cost (arXiv:2612.19204) batch-union cost-aware expert pruning policy.
// Pure C++17 header-only, host/device-friendly, zero CUDA or ggml dependencies.
//
// Contract:
// - OFF by default (CHONK_COPRUNE=0): identity pass-through.
// - Single-token (W < 2): exact identity.
// - Root anchor token (t = 0): 100% exact (never pruned, scale = 1.0f).
// - Boundary layers (il < min_layer || il >= max_phys - tail_protect): 100% exact.
// - Speculative tokens (t = 1..W-1): top k_min (default 2, hard floor >= 2) by selection score are never pruned.
// - 3-tier fetch cost map reusing [n_expert, n_layer] residency map:
//     >= 0 : VRAM resident (cost = 0.0, free, never pruned)
//     -2   : HostTier / static-pinned host RAM (cost = c_host, default 0.15)
//     -1   : NVMe cold (cost = 1.0) on NVMe-backed groups, or c_host on host-RAM-only groups
// - Pruned slots are aliased to kept_id[0] (the token's top-ranked expert, always kept),
//   marked 0 in a 64-bit keep_mask, zeroed BEFORE norm_w, and kept slots renormalized
//   (via norm_w when norm_w=true, or by sum_old / sum_kept when norm_w=false).

#include "psr-policy.h"

#include <cstdint>
#include <cstring>

#ifndef __CUDACC__
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#endif

#ifdef __CUDACC__
#define CHONK_COPRUNE_HD __host__ __device__ __forceinline__
#else
#define CHONK_COPRUNE_HD inline
#endif

namespace chonk {

constexpr int32_t kCoPruneMaxW              = 32;
constexpr int32_t kCoPruneMaxK              = kPsrMaxK; // 64
constexpr int32_t kCoPruneMaxExperts        = 1024;
constexpr int32_t kCoPruneMinKMin           = 2;
constexpr int32_t kCoPruneDefaultKMin       = 2;
constexpr int32_t kCoPruneDefaultBudget     = 0;        // 0 = lambda-only (no hard miss cap)
constexpr float   kCoPruneDefaultLambdaNvme = 0.20f;
constexpr float   kCoPruneDefaultLambdaHost = 0.50f;
constexpr float   kCoPruneDefaultCostHost   = 0.15f;
constexpr float   kCoPruneDefaultCostCold   = 1.00f;
constexpr int32_t kCoPruneDefaultMinLayer   = 2;
constexpr int32_t kCoPruneDefaultTailProt   = 2;

CHONK_COPRUNE_HD bool coprune_is_valid_nonneg_finite(float x) {
    const uint32_t b = psr_float_bits(x);
    return (b & 0x7fffffffu) < 0x7f800000u && x >= 0.0f;
}

CHONK_COPRUNE_HD bool coprune_is_valid_cost(float c) {
    const uint32_t b = psr_float_bits(c);
    return (b & 0x7fffffffu) < 0x7f800000u && c > 0.0f && c <= 1.0f;
}

// Map existing I32 [n_expert, n_layer] residency sentinel to 3-tier fetch cost:
//   >= 0 : Tier 0 VRAM resident (free, 0.0f)
//   -2   : Tier 1 HostTier / static-pinned host RAM (c_host, default 0.15f)
//   -1   : Tier 2 NVMe cold (c_cold = 1.00f) or host-RAM-only in-graph (c_cold = c_host)
CHONK_COPRUNE_HD float coprune_tier_cost(int32_t map_val, float c_host, float c_cold) {
    if (map_val >= 0) {
        return 0.0f;
    }
    if (map_val == -2) {
        return c_host;
    }
    return c_cold;
}

CHONK_COPRUNE_HD uint64_t coprune_full_mask(int32_t k) {
    if (k <= 0) {
        return 0ULL;
    }
    if (k >= 64) {
        return ~0ULL;
    }
    return (uint64_t(1) << k) - 1ULL;
}

struct CoPruneBatchStats {
    uint64_t batches        = 0;
    uint64_t experts_pruned = 0; // distinct optional union experts eliminated
    uint64_t slots_zeroed   = 0; // total (token, slot) entries zeroed across t=1..W-1
    uint64_t nvme_pruned    = 0; // distinct Tier-2 NVMe experts eliminated

    CHONK_COPRUNE_HD void reset() {
        batches        = 0;
        experts_pruned = 0;
        slots_zeroed   = 0;
        nvme_pruned    = 0;
    }
};

#ifndef __CUDACC__
namespace detail {

inline float coprune_parse_nonneg_f32(const char * s, float def, bool * parsed_out = nullptr) {
    if (parsed_out != nullptr) {
        *parsed_out = false;
    }
    if (s == nullptr || *s == '\0') {
        return def;
    }
    char * end = nullptr;
    const float v = std::strtof(s, &end);
    if (end == s || *end != '\0' || !std::isfinite(v) || v < 0.0f) {
        return def;
    }
    if (parsed_out != nullptr) {
        *parsed_out = true;
    }
    return v;
}

inline float coprune_parse_cost_f32(const char * s, float def) {
    if (s == nullptr || *s == '\0') {
        return def;
    }
    char * end = nullptr;
    const float v = std::strtof(s, &end);
    if (end == s || *end != '\0' || !std::isfinite(v) || v <= 0.0f || v > 1.0f) {
        return def;
    }
    return v;
}

} // namespace detail
#endif // !__CUDACC__

struct CoPruneConfig {
    bool     enabled      = false;                     // CHONK_COPRUNE=1 (default 0 = OFF)
    int32_t  b_miss       = kCoPruneDefaultBudget;     // CHONK_COPRUNE_BUDGET (0 = lambda-only, >0 caps non-VRAM union)
    float    lambda       = kCoPruneDefaultLambdaNvme; // CHONK_COPRUNE_LAMBDA (default 0.20 NVMe / 0.50 host-RAM)
    bool     lambda_set   = false;                     // true when CHONK_COPRUNE_LAMBDA explicitly supplied
    int32_t  k_min        = kCoPruneDefaultKMin;       // CHONK_COPRUNE_K_MIN (default 2, hard floor >= 2)
    float    cost_host    = kCoPruneDefaultCostHost;   // CHONK_COPRUNE_COST_HOST (default 0.15)
    int32_t  min_layer    = kCoPruneDefaultMinLayer;   // CHONK_COPRUNE_MIN_LAYER (default 2)
    int32_t  tail_protect = kCoPruneDefaultTailProt;   // CHONK_COPRUNE_TAIL_PROTECT (default 2)
    uint64_t expert_bytes = 0;                         // CHONK_COPRUNE_EXPERT_BYTES (optional bytes/expert override)

    CHONK_COPRUNE_HD int32_t effective_k_min(int32_t k) const {
        int32_t km = k_min < kCoPruneMinKMin ? kCoPruneMinKMin : k_min;
        if (km > kCoPruneMaxK) {
            km = kCoPruneMaxK;
        }
        if (k > 0 && km > k) {
            km = k;
        }
        return km;
    }

    CHONK_COPRUNE_HD int32_t effective_b_miss() const {
        if (b_miss <= 0) {
            return 0;
        }
        return b_miss > kCoPruneMaxExperts ? kCoPruneMaxExperts : b_miss;
    }

    CHONK_COPRUNE_HD float effective_lambda(bool is_nvme) const {
        if (lambda_set) {
            return coprune_is_valid_nonneg_finite(lambda) ? lambda : 0.0f;
        }
        if (b_miss > 0) {
            return 0.0f;
        }
        return is_nvme ? kCoPruneDefaultLambdaNvme : kCoPruneDefaultLambdaHost;
    }

    CHONK_COPRUNE_HD float effective_cost_host() const {
        return coprune_is_valid_cost(cost_host) ? cost_host : kCoPruneDefaultCostHost;
    }

    // Boundary protection using physical trunk layer count max_phys = min(schedule.n_phys, n_layer_main).
    CHONK_COPRUNE_HD bool layer_allowed(int32_t phys_layer, int32_t max_phys) const {
        if (!enabled || phys_layer < 0 || max_phys <= 0) {
            return false;
        }
        const int32_t upper = max_phys - tail_protect;
        return phys_layer >= min_layer && phys_layer < upper;
    }

#ifndef __CUDACC__
    static CoPruneConfig parse_strings(
            const char * enabled_str,
            const char * lambda_str       = nullptr,
            const char * budget_str       = nullptr,
            const char * k_min_str        = nullptr,
            const char * min_layer_str    = nullptr,
            const char * tail_protect_str = nullptr,
            const char * cost_host_str    = nullptr,
            const char * expert_bytes_str = nullptr) {
        CoPruneConfig cfg;
        cfg.enabled      = detail::psr_parse_flag(enabled_str, false);
        cfg.b_miss       = detail::psr_parse_i32_clamped(budget_str, kCoPruneDefaultBudget, 0, kCoPruneMaxExperts);
        bool lam_ok      = false;
        cfg.lambda       = detail::coprune_parse_nonneg_f32(lambda_str, kCoPruneDefaultLambdaNvme, &lam_ok);
        cfg.lambda_set   = lam_ok;
        cfg.k_min        = detail::psr_parse_i32_clamped(k_min_str, kCoPruneDefaultKMin, kCoPruneMinKMin, kCoPruneMaxK);
        cfg.min_layer    = detail::psr_parse_i32_clamped(min_layer_str, kCoPruneDefaultMinLayer, 0, 1024);
        cfg.tail_protect = detail::psr_parse_i32_clamped(tail_protect_str, kCoPruneDefaultTailProt, 0, 1024);
        cfg.cost_host    = detail::coprune_parse_cost_f32(cost_host_str, kCoPruneDefaultCostHost);
        cfg.expert_bytes = detail::psr_parse_u64(expert_bytes_str, 0);
        return cfg;
    }

    static CoPruneConfig from_env(bool * deprecated_b_miss_used = nullptr) {
        std::string s_en, s_lam, s_bud, s_kmin, s_minl, s_tail, s_chost, s_eb;
        const bool h_en    = detail::psr_read_env("CHONK_COPRUNE", s_en);
        const bool h_lam   = detail::psr_read_env("CHONK_COPRUNE_LAMBDA", s_lam);
        bool       h_bud   = detail::psr_read_env("CHONK_COPRUNE_BUDGET", s_bud);
        bool       used_legacy_b_miss = false;
        if (!h_bud) {
            h_bud = detail::psr_read_env("CHONK_COPRUNE_B_MISS", s_bud);
            if (h_bud) {
                used_legacy_b_miss = true;
                static bool warned_b_miss = false;
                if (!warned_b_miss) {
                    warned_b_miss = true;
                    std::fprintf(stderr, "[chonk] WARNING: CHONK_COPRUNE_B_MISS is deprecated, use CHONK_COPRUNE_BUDGET\n");
                }
            }
        }
        if (deprecated_b_miss_used != nullptr) {
            *deprecated_b_miss_used = used_legacy_b_miss;
        }
        bool       h_kmin  = detail::psr_read_env("CHONK_COPRUNE_K_MIN", s_kmin);
        if (!h_kmin) {
            h_kmin = detail::psr_read_env("CHONK_COPRUNE_KMIN", s_kmin);
        }
        const bool h_minl  = detail::psr_read_env("CHONK_COPRUNE_MIN_LAYER", s_minl);
        const bool h_tail  = detail::psr_read_env("CHONK_COPRUNE_TAIL_PROTECT", s_tail);
        const bool h_chost = detail::psr_read_env("CHONK_COPRUNE_COST_HOST", s_chost);
        const bool h_eb    = detail::psr_read_env("CHONK_COPRUNE_EXPERT_BYTES", s_eb);
        return parse_strings(
            h_en    ? s_en.c_str()    : nullptr,
            h_lam   ? s_lam.c_str()   : nullptr,
            h_bud   ? s_bud.c_str()   : nullptr,
            h_kmin  ? s_kmin.c_str()  : nullptr,
            h_minl  ? s_minl.c_str()  : nullptr,
            h_tail  ? s_tail.c_str()  : nullptr,
            h_chost ? s_chost.c_str() : nullptr,
            h_eb    ? s_eb.c_str()    : nullptr);
    }

    static bool psr_coop_from_env() {
        std::string s_coop;
        return detail::psr_read_env("CHONK_COPRUNE_PSR_COOP", s_coop) &&
               detail::psr_parse_flag(s_coop.c_str(), false);
    }
#endif // !__CUDACC__
};

// Deterministic candidate comparison for CoPrune optional experts:
// highest score = benefit / cost, then highest benefit, then lowest expert ID.
CHONK_COPRUNE_HD bool coprune_candidate_better(
        double score_a, double ben_a, int32_t id_a,
        double score_b, double ben_b, int32_t id_b) {
    if (id_b < 0) {
        return true;
    }
    if (score_a != score_b) {
        return score_a > score_b;
    }
    if (ben_a != ben_b) {
        return ben_a > ben_b;
    }
    return id_a < id_b;
}

// Insertion-sort (ids[0..k-1], probs[0..k-1]) descending by selection score, tie-break lower id.
CHONK_COPRUNE_HD void coprune_sort_row_desc(int32_t k, int32_t * ids, float * probs) {
    for (int32_t i = 1; i < k; ++i) {
        const int32_t key_id = ids[i];
        const float   key_p  = probs[i];
        int32_t j = i - 1;
        while (j >= 0 && (probs[j] < key_p || (probs[j] == key_p && ids[j] > key_id))) {
            ids[j + 1]   = ids[j];
            probs[j + 1] = probs[j];
            --j;
        }
        ids[j + 1]   = key_id;
        probs[j + 1] = key_p;
    }
}

// Validate a single token row (ids in [0, n_expert), unique, finite non-negative probs, positive mass),
// copy into out_sorted_ids / out_sorted_probs, and sort descending by selection score.
CHONK_COPRUNE_HD bool coprune_prepare_sorted_row(
        int32_t         k,
        int32_t         n_expert,
        const int32_t * in_ids,
        const float *   probs,
        int32_t *       out_sorted_ids,
        float *         out_sorted_probs,
        double *        out_sum_old,
        const float *   scores = nullptr) {
    if (k <= 0 || k > kCoPruneMaxK || n_expert <= 0 || n_expert > kCoPruneMaxExperts) {
        return false;
    }
    double sum_old = 0.0;
    for (int32_t i = 0; i < k; ++i) {
        const int32_t eid = in_ids[i];
        if (eid < 0 || eid >= n_expert) {
            return false;
        }
        const float p = probs[eid];
        // Negative benefits would reverse cost ordering. Keep the entire batch exact.
        if (!psr_is_finite_nonneg(p) || (scores && !psr_is_finite_nonneg(scores[eid]))) {
            return false;
        }
        for (int32_t q = 0; q < i; ++q) {
            if (out_sorted_ids[q] == eid) {
                return false;
            }
        }
        out_sorted_ids[i]   = eid;
        out_sorted_probs[i] = scores ? scores[eid] : p;
        sum_old += static_cast<double>(p);
    }
    if (!(sum_old > 0.0)) {
        return false;
    }
    coprune_sort_row_desc(k, out_sorted_ids, out_sorted_probs);
    if (out_sum_old != nullptr) {
        *out_sum_old = sum_old;
    }
    return true;
}

// Host/device reference batch-union LuckySpec CoPrune-Cost selector.
// - ids: [n_tokens * k] row-major selected expert IDs
// - probs: [n_tokens * n_expert] row-major UNBIASED router probabilities
// - tier_map: [n_expert] residency map (>=0 VRAM, -2 HostTier/pinned, -1 NVMe/cold)
// - out_ids: [n_tokens * k] aliased expert IDs (may alias ids)
// - out_scales: [n_tokens] renormalization factors sum_old[t] / sum_kept[t] (1.0f when unpruned)
// - out_keep_masks: [n_tokens] 64-bit per-slot keep mask (bit j == 1 iff slot j kept)
// - out_pruned: [n_tokens] optional per-token pruned slot counts
// Returns number of distinct optional union experts pruned (0 on identity/OFF/invalid batch).
inline int32_t coprune_select_batch(
        const CoPruneConfig & cfg,
        int32_t               n_tokens,
        int32_t               k,
        int32_t               n_expert,
        const int32_t *       ids,
        const float *         probs,
        const int32_t *       tier_map,
        float                 c_cold,
        float                 lambda,
        int32_t *             out_ids,
        float *               out_scales,
        uint64_t *            out_keep_masks,
        int32_t *             out_pruned = nullptr,
        CoPruneBatchStats *   stats      = nullptr,
        const float *         scores     = nullptr) {
    if (stats != nullptr) {
        stats->batches += 1;
    }
    if (n_tokens <= 0 || k <= 0 || ids == nullptr || out_ids == nullptr ||
            out_scales == nullptr || out_keep_masks == nullptr) {
        return 0;
    }

    const uint64_t full_mask = coprune_full_mask(k);
    auto write_identity = [&]() {
        for (int32_t t = 0; t < n_tokens; ++t) {
            const int32_t * in_row  = ids + static_cast<int64_t>(t) * k;
            int32_t *       out_row = out_ids + static_cast<int64_t>(t) * k;
            if (out_row != in_row) {
                for (int32_t j = 0; j < k; ++j) {
                    out_row[j] = in_row[j];
                }
            }
            out_scales[t]     = 1.0f;
            out_keep_masks[t] = full_mask;
            if (out_pruned != nullptr) {
                out_pruned[t] = 0;
            }
        }
    };

    const int32_t km     = cfg.effective_k_min(k);
    const int32_t b_miss = cfg.effective_b_miss();
    const float   c_host = cfg.effective_cost_host();
    if (!cfg.enabled || n_tokens < 2 || n_tokens > kCoPruneMaxW ||
            k > kCoPruneMaxK || k <= km || n_expert <= 0 || n_expert > kCoPruneMaxExperts ||
            probs == nullptr || tier_map == nullptr ||
            !coprune_is_valid_nonneg_finite(lambda) || !coprune_is_valid_cost(c_cold)) {
        write_identity();
        return 0;
    }

    // Step 1: Validate all W rows and sort each token descending by selection score.
    int32_t s_ids[kCoPruneMaxW][kCoPruneMaxK];
    float   s_probs[kCoPruneMaxW][kCoPruneMaxK];
    double  sum_old[kCoPruneMaxW];

    for (int32_t t = 0; t < n_tokens; ++t) {
        if (!coprune_prepare_sorted_row(
                k, n_expert,
                ids + static_cast<int64_t>(t) * k,
                probs + static_cast<int64_t>(t) * n_expert,
                s_ids[t], s_probs[t], &sum_old[t], scores ? scores + static_cast<int64_t>(t) * n_expert : nullptr)) {
            write_identity();
            return 0;
        }
    }

    // Step 2: Build union, mandatory set, and speculative marginal benefit.
    constexpr uint8_t kInUnion   = 1u << 0;
    constexpr uint8_t kMandatory = 1u << 1;
    constexpr uint8_t kKept      = 1u << 2;

    uint8_t state[kCoPruneMaxExperts];
    float   cost[kCoPruneMaxExperts];
    double  benefit[kCoPruneMaxExperts];
    for (int32_t e = 0; e < n_expert; ++e) {
        state[e]   = 0;
        cost[e]    = coprune_tier_cost(tier_map[e], c_host, c_cold);
        benefit[e] = 0.0;
    }

    // Root anchor token t = 0: 100% exact, all k experts mandatory.
    for (int32_t r = 0; r < k; ++r) {
        const int32_t e = s_ids[0][r];
        state[e] |= (kInUnion | kMandatory);
    }

    // Speculative tokens t = 1..W-1: top k_min (unbiased) mandatory; accumulate router mass.
    for (int32_t t = 1; t < n_tokens; ++t) {
        for (int32_t r = 0; r < k; ++r) {
            const int32_t e = s_ids[t][r];
            state[e] |= kInUnion;
            if (r < km) {
                state[e] |= kMandatory;
            }
            benefit[e] += static_cast<double>(s_probs[t][r]);
        }
    }

    // Tier 0 VRAM hits (cost == 0.0f) are free and NEVER pruned.
    int32_t n_miss_mand = 0;
    int32_t opt_ids[kCoPruneMaxExperts];
    int32_t n_opt = 0;

    for (int32_t e = 0; e < n_expert; ++e) {
        if ((state[e] & kInUnion) == 0) {
            continue;
        }
        if (cost[e] == 0.0f) {
            state[e] |= kMandatory;
        }
        if ((state[e] & kMandatory) != 0) {
            state[e] |= kKept;
            if (cost[e] > 0.0f) {
                ++n_miss_mand;
            }
        } else {
            opt_ids[n_opt++] = e;
        }
    }

    // Step 3: Greedy selection of optional experts by benefit(e) / cost(e).
    int32_t n_miss_kept = n_miss_mand;
    int32_t n_opt_kept  = 0;
    const double lam_d  = static_cast<double>(lambda);

    while (n_opt_kept < n_opt) {
        if (b_miss > 0 && n_miss_kept >= b_miss) {
            break;
        }
        int32_t best_idx   = -1;
        int32_t best_id    = -1;
        double  best_score = -1.0;
        double  best_ben   = -1.0;

        for (int32_t i = 0; i < n_opt; ++i) {
            const int32_t e = opt_ids[i];
            if (e < 0) {
                continue;
            }
            const double ben   = benefit[e];
            const double score = ben / static_cast<double>(cost[e]);
            if (coprune_candidate_better(score, ben, e, best_score, best_ben, best_id)) {
                best_idx   = i;
                best_id    = e;
                best_score = score;
                best_ben   = ben;
            }
        }

        if (best_idx < 0) {
            break;
        }
        if (lam_d > 0.0 && best_score < lam_d) {
            break;
        }
        state[best_id]   |= kKept;
        opt_ids[best_idx] = -1;
        ++n_miss_kept;
        ++n_opt_kept;
    }

    int32_t n_opt_pruned  = 0;
    int32_t n_nvme_pruned = 0;
    for (int32_t i = 0; i < n_opt; ++i) {
        const int32_t e = opt_ids[i];
        if (e >= 0) {
            ++n_opt_pruned;
            if (tier_map[e] != -2 && tier_map[e] < 0 && c_cold > c_host) {
                ++n_nvme_pruned;
            }
        }
    }

    // Step 4: Slot aliasing to kept_id[0], 64-bit keep_mask, and mandatory renormalization.
    // Token t = 0: 100% exact, original order preserved.
    {
        const int32_t * in0  = ids;
        int32_t *       out0 = out_ids;
        if (out0 != in0) {
            for (int32_t j = 0; j < k; ++j) {
                out0[j] = in0[j];
            }
        }
        out_scales[0]     = 1.0f;
        out_keep_masks[0] = full_mask;
        if (out_pruned != nullptr) {
            out_pruned[0] = 0;
        }
    }

    uint64_t total_slots_zeroed = 0;
    for (int32_t t = 1; t < n_tokens; ++t) {
        const int32_t * in_row   = ids + static_cast<int64_t>(t) * k;
        const float *   prob_row = probs + static_cast<int64_t>(t) * n_expert;
        int32_t *       out_row  = out_ids + static_cast<int64_t>(t) * k;

        int32_t orig_row[kCoPruneMaxK];
        for (int32_t j = 0; j < k; ++j) {
            orig_row[j] = in_row[j];
        }

        const int32_t kept_id0 = s_ids[t][0]; // guaranteed kept (rank 0 < k_min)
        uint64_t mask     = 0ULL;
        double   sum_kept = 0.0;
        int32_t  pruned   = 0;

        for (int32_t j = 0; j < k; ++j) {
            const int32_t e = orig_row[j];
            if ((state[e] & kKept) != 0) {
                out_row[j] = e;
                mask |= (uint64_t(1) << j);
                sum_kept += static_cast<double>(prob_row[e]);
            } else {
                out_row[j] = kept_id0;
                ++pruned;
            }
        }

        if (pruned == 0 || !(sum_kept > 0.0)) {
            for (int32_t j = 0; j < k; ++j) {
                out_row[j] = orig_row[j];
            }
            out_scales[t]     = 1.0f;
            out_keep_masks[t] = full_mask;
            if (out_pruned != nullptr) {
                out_pruned[t] = 0;
            }
        } else {
            out_scales[t]     = static_cast<float>(sum_old[t] / sum_kept);
            out_keep_masks[t] = mask;
            if (out_pruned != nullptr) {
                out_pruned[t] = pruned;
            }
            total_slots_zeroed += static_cast<uint64_t>(pruned);
        }
    }

    if (stats != nullptr) {
        stats->experts_pruned += static_cast<uint64_t>(n_opt_pruned);
        stats->slots_zeroed   += total_slots_zeroed;
        stats->nvme_pruned    += static_cast<uint64_t>(n_nvme_pruned);
    }

    return n_opt_pruned;
}

} // namespace chonk

#undef CHONK_COPRUNE_HD
