#pragma once

// Wave A4 PSR (--chonk-fast) tail-only cache-steered routing policy.
// Pure C++17 header-only, host/device-friendly, zero CUDA or ggml dependencies.
//
// Contract:
// - OFF by default (CHONK_FAST_PSR=0): identity pass-through.
// - Never touches the top protect_top (default 2, floor 2) selected experts, even if cold.
// - Only replaces up to max_replace (default 2) cold tail experts (j >= protect_top),
//   scanning from the lightest tail rank upward (k-1 down to protect_top).
// - A VRAM-resident candidate c (not already in the selected set) qualifies iff:
//       cand_prob >= (1 - tau) * cold_prob   (tau in [0, 1), default 0.45)
//   (equivalently, cold_prob / cand_prob <= 1 / (1 - tau) for positive probs).
// - Deterministic tie-breaking: highest cand_prob, then lowest expert ID.
// - Replaced slot receives c's TRUE router probability (not the cold expert's weight),
//   and the final k weights are renormalized to preserve the original top-k mass sum.

#include <cstdint>
#include <cstring>

#ifndef __CUDACC__
#include <cmath>
#include <cstdlib>
#include <string>
#endif

#ifdef __CUDACC__
#define CHONK_PSR_HD __host__ __device__ __forceinline__
#else
#define CHONK_PSR_HD inline
#endif

namespace chonk {

constexpr int32_t kPsrMaxK              = 64;
constexpr int32_t kPsrMaxReplaceCap     = 8;
constexpr int32_t kPsrMinProtectTop     = 2;
constexpr float   kPsrDefaultTau        = 0.45f;
constexpr int32_t kPsrDefaultProtectTop = 2;
constexpr int32_t kPsrDefaultMaxReplace = 2;
constexpr int32_t kPsrDefaultMinLayer   = 2;

struct PsrExpert {
    int32_t id   = -1;
    float   prob = 0.0f;
};

struct PsrStats {
    uint64_t calls              = 0;
    uint64_t candidates_checked = 0;
    uint64_t tail_replaced      = 0;
    uint64_t bytes_saved_est    = 0;

    CHONK_PSR_HD void reset() {
        calls              = 0;
        candidates_checked = 0;
        tail_replaced      = 0;
        bytes_saved_est    = 0;
    }
};

// Resident lookup backed by an int32 slot map (slot_map[e] >= 0 means VRAM-resident).
struct PsrSlotMapLookup {
    const int32_t * slot_map = nullptr;
    int32_t         n_expert = 0;

    CHONK_PSR_HD bool operator()(int32_t id) const {
        return slot_map != nullptr && id >= 0 && id < n_expert && slot_map[id] >= 0;
    }
};

// Resident lookup backed by a 64-bit word bitmask (bit e set means VRAM-resident).
struct PsrBitmaskLookup {
    const uint64_t * words    = nullptr;
    int32_t          n_expert = 0;

    CHONK_PSR_HD bool operator()(int32_t id) const {
        if (words == nullptr || id < 0 || id >= n_expert) {
            return false;
        }
        const uint32_t u = static_cast<uint32_t>(id);
        return ((words[u >> 6] >> (u & 63u)) & uint64_t(1)) != 0;
    }
};

// Bit-level float predicates safe under CUDA --use_fast_math and host builds.
CHONK_PSR_HD uint32_t psr_float_bits(float x) {
    uint32_t b = 0;
    std::memcpy(&b, &x, sizeof(b));
    return b;
}

CHONK_PSR_HD bool psr_is_finite_nonneg(float x) {
    const uint32_t b = psr_float_bits(x);
    return (b & 0x7fffffffu) < 0x7f800000u && x >= 0.0f;
}

CHONK_PSR_HD bool psr_is_positive_finite(float x) {
    const uint32_t b = psr_float_bits(x);
    return (b & 0x7fffffffu) < 0x7f800000u && x > 0.0f;
}

CHONK_PSR_HD bool psr_is_valid_tau(float tau) {
    const uint32_t b = psr_float_bits(tau);
    return (b & 0x7fffffffu) < 0x7f800000u && tau >= 0.0f && tau < 1.0f;
}

// Negative or masked scores have no probability ratio. Preserve the original route.
// Returns true iff cand_prob >= (1 - tau) * cold_prob using double precision
// so host and device threshold boundaries match deterministically.
CHONK_PSR_HD bool psr_threshold_passes(float cold_prob, float cand_prob, float tau) {
    if (!psr_is_positive_finite(cand_prob) || !psr_is_finite_nonneg(cold_prob) || !psr_is_valid_tau(tau)) {
        return false;
    }
    return static_cast<double>(cand_prob) >= (1.0 - static_cast<double>(tau)) * static_cast<double>(cold_prob);
}

// Deterministic candidate ordering: highest cand_prob, then lowest expert ID.
CHONK_PSR_HD bool psr_candidate_better(float cand_prob, int32_t cand_id, float best_prob, int32_t best_id) {
    return best_id < 0 || cand_prob > best_prob || (cand_prob == best_prob && cand_id < best_id);
}

CHONK_PSR_HD bool psr_contains_id(const int32_t * ids, int32_t k, int32_t target) {
    for (int32_t i = 0; i < k; ++i) {
        if (ids[i] == target) {
            return true;
        }
    }
    return false;
}

#ifndef __CUDACC__
namespace detail {

inline bool psr_read_env(const char * name, std::string & out) {
    out.clear();
    if (name == nullptr || *name == '\0') {
        return false;
    }
#ifdef _MSC_VER
    char * buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) {
        return false;
    }
    out.assign(buf);
    std::free(buf);
    return !out.empty();
#else
    const char * val = std::getenv(name);
    if (val == nullptr || *val == '\0') {
        return false;
    }
    out.assign(val);
    return true;
#endif
}

inline bool psr_parse_flag(const char * s, bool def) {
    if (s == nullptr || *s == '\0') {
        return def;
    }
    if (std::strcmp(s, "1") == 0 || std::strcmp(s, "true") == 0 || std::strcmp(s, "TRUE") == 0) {
        return true;
    }
    if (std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0 || std::strcmp(s, "FALSE") == 0) {
        return false;
    }
    return def;
}

inline float psr_parse_tau(const char * s, float def) {
    if (s == nullptr || *s == '\0') {
        return def;
    }
    char * end = nullptr;
    const float v = std::strtof(s, &end);
    if (end == s || *end != '\0' || !std::isfinite(v) || v < 0.0f || v >= 1.0f) {
        return def;
    }
    return v;
}

inline int32_t psr_parse_i32_clamped(const char * s, int32_t def, int32_t lo, int32_t hi) {
    if (s == nullptr || *s == '\0') {
        return def;
    }
    char * end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0') {
        return def;
    }
    if (v < static_cast<long>(lo)) {
        return lo;
    }
    if (v > static_cast<long>(hi)) {
        return hi;
    }
    return static_cast<int32_t>(v);
}

inline uint64_t psr_parse_u64(const char * s, uint64_t def) {
    if (s == nullptr || *s == '\0' || s[0] == '-') {
        return def;
    }
    char * end = nullptr;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (end == s || *end != '\0') {
        return def;
    }
    return static_cast<uint64_t>(v);
}

} // namespace detail
#endif // !__CUDACC__

struct PsrConfig {
    bool     enabled      = false;                  // CHONK_FAST_PSR=1 (default 0 = OFF)
    float    tau          = kPsrDefaultTau;         // CHONK_FAST_PSR_TAU (default 0.45)
    int32_t  protect_top  = kPsrDefaultProtectTop;  // CHONK_FAST_PSR_PROTECT_TOP (default 2, floor 2)
    int32_t  max_replace  = kPsrDefaultMaxReplace;  // CHONK_FAST_PSR_MAX_REPLACE (default 2)
    int32_t  min_layer    = kPsrDefaultMinLayer;    // CHONK_FAST_PSR_MIN_LAYER (default 2; layers 0-1 stay exact)
    uint64_t expert_bytes = 0;                      // CHONK_FAST_PSR_EXPERT_BYTES (optional bytes/expert estimate)

    CHONK_PSR_HD int32_t effective_protect_top() const {
        if (protect_top < kPsrMinProtectTop) {
            return kPsrMinProtectTop;
        }
        return protect_top > kPsrMaxK ? kPsrMaxK : protect_top;
    }

    CHONK_PSR_HD int32_t effective_max_replace() const {
        if (max_replace <= 0) {
            return 0;
        }
        return max_replace > kPsrMaxReplaceCap ? kPsrMaxReplaceCap : max_replace;
    }

    CHONK_PSR_HD bool layer_allowed(int32_t layer_idx) const {
        return enabled && layer_idx >= min_layer;
    }

#ifndef __CUDACC__
    static PsrConfig parse_strings(
            const char * enabled_str,
            const char * tau_str,
            const char * protect_top_str,
            const char * max_replace_str,
            const char * min_layer_str    = nullptr,
            const char * expert_bytes_str = nullptr) {
        PsrConfig cfg;
        cfg.enabled      = detail::psr_parse_flag(enabled_str, false);
        cfg.tau          = detail::psr_parse_tau(tau_str, kPsrDefaultTau);
        cfg.protect_top  = detail::psr_parse_i32_clamped(protect_top_str, kPsrDefaultProtectTop, kPsrMinProtectTop, kPsrMaxK);
        cfg.max_replace  = detail::psr_parse_i32_clamped(max_replace_str, kPsrDefaultMaxReplace, 0, kPsrMaxReplaceCap);
        cfg.min_layer    = detail::psr_parse_i32_clamped(min_layer_str, kPsrDefaultMinLayer, 0, 1024);
        cfg.expert_bytes = detail::psr_parse_u64(expert_bytes_str, 0);
        return cfg;
    }

    static PsrConfig from_env() {
        std::string s_enabled, s_tau, s_protect, s_max_rep, s_min_layer, s_exp_bytes;
        const bool h_enabled   = detail::psr_read_env("CHONK_FAST_PSR", s_enabled);
        const bool h_tau       = detail::psr_read_env("CHONK_FAST_PSR_TAU", s_tau);
        const bool h_protect   = detail::psr_read_env("CHONK_FAST_PSR_PROTECT_TOP", s_protect);
        const bool h_max_rep   = detail::psr_read_env("CHONK_FAST_PSR_MAX_REPLACE", s_max_rep);
        const bool h_min_layer = detail::psr_read_env("CHONK_FAST_PSR_MIN_LAYER", s_min_layer);
        const bool h_exp_bytes = detail::psr_read_env("CHONK_FAST_PSR_EXPERT_BYTES", s_exp_bytes);
        return parse_strings(
            h_enabled   ? s_enabled.c_str()   : nullptr,
            h_tau       ? s_tau.c_str()       : nullptr,
            h_protect   ? s_protect.c_str()   : nullptr,
            h_max_rep   ? s_max_rep.c_str()   : nullptr,
            h_min_layer ? s_min_layer.c_str() : nullptr,
            h_exp_bytes ? s_exp_bytes.c_str() : nullptr);
    }
#endif // !__CUDACC__
};

// Core deterministic tail-only cache-steered routing selector (separate ID/prob arrays).
// - in_ids[0..k-1], in_probs[0..k-1]: exact top-k sorted descending by selection score.
// - scores: optional dense rank/threshold scores. Only true probabilities contribute to mass.
// - is_resident(expert_id): returns true iff expert_id is currently VRAM-resident.
// - candidates[0..n_candidates-1]: candidate cached experts with their TRUE router probabilities.
// - out_ids[0..k-1], out_probs[0..k-1]: output experts and renormalized weights (may alias inputs).
// Returns the number of cold tail experts replaced (0 on identity/OFF/invalid row).
template <typename IsResidentFn>
CHONK_PSR_HD int32_t psr_select_tail(
        const PsrConfig & cfg,
        int32_t           k,
        const int32_t *   in_ids,
        const float *     in_probs,
        IsResidentFn      is_resident,
        const PsrExpert * candidates,
        int32_t           n_candidates,
        int32_t *         out_ids,
        float *           out_probs,
        PsrStats *        stats        = nullptr,
        uint64_t          expert_bytes = 0,
        const float *     scores       = nullptr) {
    if (stats != nullptr) {
        stats->calls += 1;
    }
    if (k <= 0 || k > kPsrMaxK || in_ids == nullptr || in_probs == nullptr || out_ids == nullptr || out_probs == nullptr) {
        return 0;
    }

    // Copy inputs locally first so aliasing (out == in) is always safe and identity is exact.
    int32_t work_ids[kPsrMaxK];
    float   work_probs[kPsrMaxK];
    for (int32_t i = 0; i < k; ++i) {
        work_ids[i]   = in_ids[i];
        work_probs[i] = in_probs[i];
        out_ids[i]    = in_ids[i];
        out_probs[i]  = in_probs[i];
    }

    const int32_t protect_top = cfg.effective_protect_top();
    const int32_t max_replace = cfg.effective_max_replace();
    if (!cfg.enabled || max_replace <= 0 || k <= protect_top || !psr_is_valid_tau(cfg.tau)) {
        return 0;
    }
    if (candidates == nullptr || n_candidates <= 0) {
        return 0;
    }

    // Validate top-k row: non-negative unique IDs, finite probabilities, descending scores, positive mass.
    double sum_old = 0.0;
    for (int32_t i = 0; i < k; ++i) {
        if (work_ids[i] < 0 || !psr_is_finite_nonneg(work_probs[i])) {
            return 0;
        }
        const float score = scores ? scores[work_ids[i]] : work_probs[i];
        if (!psr_is_finite_nonneg(score) || (i > 0 && (scores ? scores[work_ids[i - 1]] : work_probs[i - 1]) < score)) {
            return 0;
        }
        for (int32_t p = 0; p < i; ++p) {
            if (work_ids[p] == work_ids[i]) {
                return 0;
            }
        }
        sum_old += static_cast<double>(work_probs[i]);
    }
    if (!(sum_old > 0.0)) {
        return 0;
    }

    // Scan cold tail slots from lightest rank upward (k-1 down to protect_top).
    // Top [0, protect_top) are NEVER visited or modified.
    int32_t  replaced = 0;
    uint64_t checked  = 0;

    for (int32_t j = k - 1; j >= protect_top && replaced < max_replace; --j) {
        const int32_t cold_id   = work_ids[j];
        const float   cold_score = scores ? scores[cold_id] : work_probs[j];
        if (is_resident(cold_id)) {
            continue;
        }

        int32_t best_id   = -1;
        float   best_prob = 0.0f;
        float   best_score = 0.0f;

        for (int32_t m = 0; m < n_candidates; ++m) {
            checked += 1;
            const int32_t cid   = candidates[m].id;
            const float   cprob = candidates[m].prob;
            if (cid < 0 || !is_resident(cid)) {
                continue;
            }
            if (psr_contains_id(work_ids, k, cid)) {
                continue;
            }
            const float score = scores ? scores[cid] : cprob;
            if (!psr_is_positive_finite(cprob) || !psr_threshold_passes(cold_score, score, cfg.tau)) {
                continue;
            }
            if (psr_candidate_better(score, cid, best_score, best_id)) {
                best_id   = cid;
                best_prob = cprob;
                best_score = score;
            }
        }

        if (best_id >= 0) {
            work_ids[j]   = best_id;
            work_probs[j] = best_prob; // use candidate's TRUE router probability
            replaced += 1;
        }
    }

    if (stats != nullptr) {
        stats->candidates_checked += checked;
    }

    if (replaced == 0) {
        return 0;
    }

    // Renormalize final k weights so their sum matches the original top-k probability mass.
    double sum_raw = 0.0;
    for (int32_t i = 0; i < k; ++i) {
        sum_raw += static_cast<double>(work_probs[i]);
    }
    if (!(sum_raw > 0.0)) {
        return 0;
    }

    const double scale = sum_old / sum_raw;
    for (int32_t i = 0; i < k; ++i) {
        out_ids[i]   = work_ids[i];
        out_probs[i] = static_cast<float>(static_cast<double>(work_probs[i]) * scale);
    }

    if (stats != nullptr) {
        stats->tail_replaced += static_cast<uint64_t>(replaced);
        const uint64_t bpe = expert_bytes > 0 ? expert_bytes : cfg.expert_bytes;
        stats->bytes_saved_est += static_cast<uint64_t>(replaced) * bpe;
    }

    return replaced;
}

// Convenience overload operating on PsrExpert(id, prob) structs (out_selected may alias in_selected).
template <typename IsResidentFn>
CHONK_PSR_HD int32_t psr_select_tail(
        const PsrConfig & cfg,
        int32_t           k,
        const PsrExpert * in_selected,
        IsResidentFn      is_resident,
        const PsrExpert * candidates,
        int32_t           n_candidates,
        PsrExpert *       out_selected,
        PsrStats *        stats        = nullptr,
        uint64_t          expert_bytes = 0) {
    if (k <= 0 || k > kPsrMaxK || in_selected == nullptr || out_selected == nullptr) {
        if (stats != nullptr) {
            stats->calls += 1;
        }
        return 0;
    }
    int32_t in_ids[kPsrMaxK];
    float   in_probs[kPsrMaxK];
    int32_t out_ids[kPsrMaxK];
    float   out_probs[kPsrMaxK];
    for (int32_t i = 0; i < k; ++i) {
        in_ids[i]   = in_selected[i].id;
        in_probs[i] = in_selected[i].prob;
    }
    const int32_t replaced = psr_select_tail(
        cfg, k, in_ids, in_probs, is_resident, candidates, n_candidates, out_ids, out_probs, stats, expert_bytes);
    for (int32_t i = 0; i < k; ++i) {
        out_selected[i].id   = out_ids[i];
        out_selected[i].prob = out_probs[i];
    }
    return replaced;
}

// Dense convenience variant: scans all [0, n_expert) VRAM-resident experts directly from router_probs[n_expert].
template <typename IsResidentFn>
CHONK_PSR_HD int32_t psr_select_tail_dense(
        const PsrConfig & cfg,
        int32_t           k,
        int32_t           n_expert,
        const int32_t *   in_ids,
        const float *     router_probs,
        IsResidentFn      is_resident,
        int32_t *         out_ids,
        float *           out_probs,
        PsrStats *        stats        = nullptr,
        uint64_t          expert_bytes = 0,
        const float *     scores       = nullptr) {
    if (stats != nullptr) {
        stats->calls += 1;
    }
    if (k <= 0 || k > kPsrMaxK || n_expert <= 0 || in_ids == nullptr || router_probs == nullptr ||
            out_ids == nullptr || out_probs == nullptr) {
        return 0;
    }

    int32_t work_ids[kPsrMaxK];
    float   work_probs[kPsrMaxK];
    for (int32_t i = 0; i < k; ++i) {
        const int32_t eid = in_ids[i];
        const float   ep  = (eid >= 0 && eid < n_expert) ? router_probs[eid] : 0.0f;
        work_ids[i]   = eid;
        work_probs[i] = ep;
        out_ids[i]    = eid;
        out_probs[i]  = ep;
    }

    const int32_t protect_top = cfg.effective_protect_top();
    const int32_t max_replace = cfg.effective_max_replace();
    if (!cfg.enabled || max_replace <= 0 || k <= protect_top || !psr_is_valid_tau(cfg.tau)) {
        return 0;
    }

    double sum_old = 0.0;
    for (int32_t i = 0; i < k; ++i) {
        if (work_ids[i] < 0 || work_ids[i] >= n_expert || !psr_is_finite_nonneg(work_probs[i])) {
            return 0;
        }
        const float score = scores ? scores[work_ids[i]] : work_probs[i];
        if (!psr_is_finite_nonneg(score) || (i > 0 && (scores ? scores[work_ids[i - 1]] : work_probs[i - 1]) < score)) {
            return 0;
        }
        for (int32_t p = 0; p < i; ++p) {
            if (work_ids[p] == work_ids[i]) {
                return 0;
            }
        }
        sum_old += static_cast<double>(work_probs[i]);
    }
    if (!(sum_old > 0.0)) {
        return 0;
    }

    int32_t  replaced = 0;
    uint64_t checked  = 0;

    for (int32_t j = k - 1; j >= protect_top && replaced < max_replace; --j) {
        const int32_t cold_id   = work_ids[j];
        const float   cold_score = scores ? scores[cold_id] : work_probs[j];
        if (is_resident(cold_id)) {
            continue;
        }

        int32_t best_id   = -1;
        float   best_prob = 0.0f;
        float   best_score = 0.0f;

        for (int32_t e = 0; e < n_expert; ++e) {
            if (!is_resident(e)) {
                continue;
            }
            checked += 1;
            if (psr_contains_id(work_ids, k, e)) {
                continue;
            }
            const float cprob = router_probs[e];
            const float score = scores ? scores[e] : cprob;
            if (!psr_is_positive_finite(cprob) || !psr_threshold_passes(cold_score, score, cfg.tau)) {
                continue;
            }
            if (psr_candidate_better(score, e, best_score, best_id)) {
                best_id   = e;
                best_prob = cprob;
                best_score = score;
            }
        }

        if (best_id >= 0) {
            work_ids[j]   = best_id;
            work_probs[j] = best_prob;
            replaced += 1;
        }
    }

    if (stats != nullptr) {
        stats->candidates_checked += checked;
    }

    if (replaced == 0) {
        return 0;
    }

    double sum_raw = 0.0;
    for (int32_t i = 0; i < k; ++i) {
        sum_raw += static_cast<double>(work_probs[i]);
    }
    if (!(sum_raw > 0.0)) {
        return 0;
    }

    const double scale = sum_old / sum_raw;
    for (int32_t i = 0; i < k; ++i) {
        out_ids[i]   = work_ids[i];
        out_probs[i] = static_cast<float>(static_cast<double>(work_probs[i]) * scale);
    }

    if (stats != nullptr) {
        stats->tail_replaced += static_cast<uint64_t>(replaced);
        const uint64_t bpe = expert_bytes > 0 ? expert_bytes : cfg.expert_bytes;
        stats->bytes_saved_est += static_cast<uint64_t>(replaced) * bpe;
    }

    return replaced;
}

} // namespace chonk

#undef CHONK_PSR_HD
