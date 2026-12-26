#pragma once

// Optional DFly2.1 verify-length policies: acceptance EWMA or confidence + MoE cost.
// All are disabled by default.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace chonk {

struct Dfly21AdaptiveConfig {
    bool  enabled      = false; // CHONK_DFLY21_ADAPTIVE (default 0)
    float alpha_miss   = 0.45f; // CHONK_DFLY21_ALPHA_MISS (default 0.45)
    float beta         = 0.72f; // CHONK_DFLY21_BETA (default 0.72)
    int   k_min        = 1;     // CHONK_DFLY21_K_MIN (default 1)
    float cum_conf_min = 0.0f;  // CHONK_DFLY21_CUM_CONF_MIN (default 0.0, PASTree-style survival floor)
};

namespace detail {

inline bool dfly21_parse_env_bool(const char * name, bool default_val) {
    const char * env = std::getenv(name);
    if (!env || !env[0]) {
        return default_val;
    }
    if (std::strcmp(env, "1") == 0 ||
        std::strcmp(env, "true") == 0 ||
        std::strcmp(env, "TRUE") == 0 ||
        std::strcmp(env, "yes") == 0 ||
        std::strcmp(env, "on") == 0) {
        return true;
    }
    if (std::strcmp(env, "0") == 0 ||
        std::strcmp(env, "false") == 0 ||
        std::strcmp(env, "FALSE") == 0 ||
        std::strcmp(env, "no") == 0 ||
        std::strcmp(env, "off") == 0) {
        return false;
    }
    char * end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end != env) {
        return v != 0;
    }
    return default_val;
}

inline float dfly21_parse_env_float(const char * name, float default_val, float min_val, float max_val) {
    const char * env = std::getenv(name);
    if (!env || !env[0]) {
        return default_val;
    }
    char * end = nullptr;
    const float v = std::strtof(env, &end);
    if (end == env || !std::isfinite(v)) {
        return default_val;
    }
    return std::max(min_val, std::min(max_val, v));
}

inline int dfly21_parse_env_int(const char * name, int default_val, int min_val, int max_val) {
    const char * env = std::getenv(name);
    if (!env || !env[0]) {
        return default_val;
    }
    char * end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end == env) {
        return default_val;
    }
    if (v < (long) min_val) {
        return min_val;
    }
    if (v > (long) max_val) {
        return max_val;
    }
    return (int) v;
}

} // namespace detail

inline Dfly21AdaptiveConfig dfly21_adaptive_config_from_env() {
    Dfly21AdaptiveConfig cfg;
    cfg.enabled      = detail::dfly21_parse_env_bool("CHONK_DFLY21_ADAPTIVE", false);
    cfg.alpha_miss   = detail::dfly21_parse_env_float("CHONK_DFLY21_ALPHA_MISS", 0.45f, 0.0f, 100.0f);
    cfg.beta         = detail::dfly21_parse_env_float("CHONK_DFLY21_BETA", 0.72f, 0.01f, 4.0f);
    cfg.k_min        = detail::dfly21_parse_env_int("CHONK_DFLY21_K_MIN", 1, 0, 64);
    cfg.cum_conf_min = detail::dfly21_parse_env_float("CHONK_DFLY21_CUM_CONF_MIN", 0.0f, 0.0f, 1.0f);
    return cfg;
}

struct Dfly21EwmaConfig {
    bool  enabled    = false;
    bool  discrete   = true;
    float alpha      = 0.35f;
    int   min_draft  = 1;
    int   max_draft  = 7;
    int   hysteresis = 2; // consecutive rounds outside the dead band
};

inline Dfly21EwmaConfig dfly21_ewma_config_from_env(int n_min, int n_max) {
    Dfly21EwmaConfig cfg;
    cfg.enabled = detail::dfly21_parse_env_bool("CHONK_DFLY21_EWMA_ADAPT", false);
    if (!cfg.enabled || n_max <= 0) {
        return {};
    }
    const int floor = std::max(1, std::min(n_min, n_max));
    cfg.discrete   = detail::dfly21_parse_env_bool("CHONK_DFLY21_EWMA_DISCRETE", true);
    cfg.alpha      = detail::dfly21_parse_env_float("CHONK_DFLY21_EWMA_ALPHA", cfg.alpha, 0.01f, 1.0f);
    cfg.hysteresis = detail::dfly21_parse_env_int("CHONK_DFLY21_EWMA_HYSTERESIS", 2, 1, 64);
    cfg.max_draft  = detail::dfly21_parse_env_int("CHONK_DFLY21_EWMA_MAX_DRAFT", n_max, floor, n_max);
    cfg.min_draft  = detail::dfly21_parse_env_int("CHONK_DFLY21_EWMA_MIN_DRAFT", floor, floor, cfg.max_draft);
    return cfg;
}

// Keep the drafter graph fixed. Only shorten the prefix offered to the target.
// Utilization, unlike raw accepted length, can recover even at one draft token.
struct Dfly21EwmaState {
    float utilization = 0.6f;
    int   width       = 0;
    int   streak      = 0;
    bool  pending     = false;

    int limit(const Dfly21EwmaConfig & cfg, int available) {
        if (!cfg.enabled) {
            return available;
        }
        if (!width) {
            width = cfg.max_draft;
        }
        // A shorter caller cap or confidence cutoff censors the observation.
        pending = available >= width;
        return std::min(available, width);
    }

    void observe(const Dfly21EwmaConfig & cfg, int accepted) {
        if (!pending) {
            return;
        }
        pending = false;
        const float sample = (float) std::min(accepted, width) / width;
        utilization += cfg.alpha * (sample - utilization);
        // Require the latest sample to agree with the trend after a topic change.
        const int dir = utilization < 0.30f && sample <= 0.5f && width > cfg.min_draft ? -1 :
                        utilization > 0.80f && sample >= 0.8f && width < cfg.max_draft ?  1 : 0;
        streak = dir * streak > 0 ? streak + dir : dir;
        if (std::abs(streak) >= cfg.hysteresis) {
            // Odd draft lengths give even verify widths. Honor explicit endpoints.
            const int step = cfg.discrete && width % 2 == 1 ? 2 : 1;
            width = std::max(cfg.min_draft, std::min(cfg.max_draft, width + dir * step));
            streak = 0;
        }
    }
};

// Track recent MoE VRAM cache hit rate from cumulative llama_chonk_moe_counters.
// Uses per-round deltas with EWMA smoothing so decode hit rate is not diluted by long prefill.
struct Dfly21VramHitTracker {
    uint64_t prev_hits   = 0;
    uint64_t prev_misses = 0;
    float    ema_hit     = 1.0f;
    bool     initialized = false;

    float update(uint64_t hits, uint64_t misses, bool valid) {
        if (!valid) {
            ema_hit     = 1.0f;
            initialized = false;
            return 1.0f;
        }
        const uint64_t dh = hits   >= prev_hits   ? (hits   - prev_hits)   : hits;
        const uint64_t dm = misses >= prev_misses ? (misses - prev_misses) : misses;
        prev_hits   = hits;
        prev_misses = misses;

        const uint64_t d_tot = dh + dm;
        if (d_tot > 0) {
            const float cur = (float) ((double) dh / (double) d_tot);
            ema_hit = initialized ? (0.35f * cur + 0.65f * ema_hit) : cur;
            initialized = true;
        } else if (!initialized) {
            return 1.0f;
        }
        return std::max(0.0f, std::min(1.0f, ema_hit));
    }
};

// Choose optimal speculative verify length k in [k_min..n_draft] maximizing E[acc(k)] / C(k):
//   S[j]      = prod_{i=0..j} clamp(conf[i], 0, 1)
//   E[acc(k)] = 1.0 + sum_{j=0..k-1} S[j]
//   C(k)      = 1.0 + alpha_miss * (1.0 - vram_hit_rate) * (pow(k + 1, beta) - 1.0)
// Optionally enforces a PASTree-style cumulative survival threshold S[j] >= cfg.cum_conf_min.
// When cfg.enabled == false and cfg.cum_conf_min <= 0.0, returns n_draft unchanged.
inline int dfly21_choose_verify_len(
        const float                * conf,
        int                          n_draft,
        const Dfly21AdaptiveConfig & cfg,
        float                        recent_vram_hit_rate) {
    if (n_draft <= 0) {
        return 0;
    }
    const bool use_cum_min = std::isfinite(cfg.cum_conf_min) && cfg.cum_conf_min > 0.0f;
    if (!cfg.enabled && !use_cum_min) {
        return n_draft;
    }
    if (conf == nullptr) {
        return n_draft;
    }

    const float hit = std::isfinite(recent_vram_hit_rate)
            ? std::max(0.0f, std::min(1.0f, recent_vram_hit_rate))
            : 1.0f;
    const float alpha_miss = (std::isfinite(cfg.alpha_miss) && cfg.alpha_miss >= 0.0f)
            ? cfg.alpha_miss
            : 0.45f;
    const float beta = (std::isfinite(cfg.beta) && cfg.beta > 0.0f)
            ? cfg.beta
            : 0.72f;
    const float miss_scale = alpha_miss * (1.0f - hit);

    int k_hi = n_draft;
    if (use_cum_min) {
        float surv = 1.0f;
        k_hi = 0;
        for (int j = 0; j < n_draft; ++j) {
            const float c = std::isfinite(conf[j]) ? std::max(0.0f, std::min(1.0f, conf[j])) : 0.0f;
            surv *= c;
            if (surv < cfg.cum_conf_min) {
                break;
            }
            k_hi = j + 1;
        }
    }

    if (!cfg.enabled) {
        return k_hi;
    }

    const int k_lo = std::max(0, std::min(cfg.k_min, n_draft));
    if (k_hi < k_lo) {
        return k_hi;
    }

    int   best_k     = k_lo;
    float best_score = -1.0f;

    float surv     = 1.0f;
    float exp_acc  = 1.0f;

    if (k_lo == 0) {
        best_k     = 0;
        best_score = 1.0f; // E[acc(0)] / C(0) = 1.0 / 1.0
    }

    for (int k = 1; k <= k_hi; ++k) {
        const float c = std::isfinite(conf[k - 1]) ? std::max(0.0f, std::min(1.0f, conf[k - 1])) : 0.0f;
        surv    *= c;
        exp_acc += surv;

        if (k < k_lo) {
            continue;
        }

        const float cost  = 1.0f + miss_scale * (std::pow((float) (k + 1), beta) - 1.0f);
        const float score = exp_acc / cost;
        if (score > best_score) {
            best_score = score;
            best_k     = k;
        }
    }

    return best_k;
}

} // namespace chonk
