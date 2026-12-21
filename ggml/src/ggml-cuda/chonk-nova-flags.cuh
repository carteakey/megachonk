#pragma once

#include <cstdlib>
#include <cstring>

#ifdef _WIN32
#include <stdlib.h>
#endif

// Opt-in feature flags for NOVA-8 SM86 Qwen4/MoE fusions (ALL default to 0 = OFF for 100% bit-exact upstream oracle).
// Set CHONK_NOVA_ALL=1 to enable all verified optimizations, or set individual flags to 1 / 0.
// Individual flags always take precedence over CHONK_NOVA_ALL.
// CHONK_TURBO=1 / --chonk-turbo applies the proven 0-ULP NemoChonk profile (see chonk_turbo_apply).

static inline int chonk_nova_env_int_uncached(const char * name, int fallback) {
    const char * val = std::getenv(name);
    if (val != nullptr && val[0] != '\0') {
        return std::atoi(val);
    }
    return fallback;
}

static inline bool chonk_env_is_one(const char * name) {
    const char * val = std::getenv(name);
    return val != nullptr && val[0] == '1' && val[1] == '\0';
}

static inline bool chonk_turbo_enabled() {
    return chonk_env_is_one("CHONK_TURBO");
}

static inline void chonk_setenv_if_unset(const char * name, const char * value) {
    const char * cur = std::getenv(name);
    if (cur != nullptr && cur[0] != '\0') {
        return;
    }
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 0);
#endif
}

// Apply proven 0-ULP flags when CHONK_TURBO=1. Individual env values always win.
// cc/nsm are optional device hints for the per-SM profile (0 = host-only / unknown).
static inline void chonk_turbo_apply_sm(int cc, int nsm) {
    if (!chonk_turbo_enabled()) {
        return;
    }
    chonk_setenv_if_unset("LLAMA_NEMOCHONK_GDP3", "compact");
    chonk_setenv_if_unset("CHONK_NOVA_ALL", "1");
    chonk_setenv_if_unset("CHONK_MMQ_FEW_AUTO", "1");
    chonk_setenv_if_unset("CHONK_MMQ_FEW_MMID_MIN", "1");
    chonk_setenv_if_unset("CHONK_MMQ_FEW_IQ", "1");
    chonk_setenv_if_unset("CHONK_DUALBANK_STREAM", "1");
    chonk_setenv_if_unset("CHONK_FUSED_WIDE_STEP", "1");
    chonk_setenv_if_unset("LLAMA_CHONK_BATCHED_PREFILL", "1");
    chonk_setenv_if_unset("LLAMA_CHONK_MEGAFUSE", "1");

    // Per-SM extras: keep the same 0-ULP set on every supported arch.
    (void) cc;
    (void) nsm;
}

static inline void chonk_turbo_apply() {
    chonk_turbo_apply_sm(0, 0);
}

static inline bool chonk_nova_env_flag_impl(const char * name, bool default_in_all) {
    chonk_turbo_apply();
    const char * val = std::getenv(name);
    if (val != nullptr && val[0] != '\0') {
        return std::atoi(val) != 0;
    }
    if (default_in_all) {
        const char * all_val = std::getenv("CHONK_NOVA_ALL");
        if (all_val != nullptr && all_val[0] != '\0') {
            return std::atoi(all_val) != 0;
        }
        if (chonk_turbo_enabled()) {
            return true;
        }
    }
    return false;
}

#define DEFINE_CHONK_NOVA_FLAG(fn_name, env_name, in_all)                           \
    static inline bool fn_name() {                                                  \
        static const bool cached = chonk_nova_env_flag_impl(env_name, in_all);      \
        return cached;                                                              \
    }

// 0-ULP launch fusions & intra-graph Q8_1 activation cache
DEFINE_CHONK_NOVA_FLAG(chonk_nova_flag_mixed_shexp, "CHONK_NOVA_MIXED_SHEXP", true)
DEFINE_CHONK_NOVA_FLAG(chonk_nova_flag_q8_1_cache,  "CHONK_NOVA_Q8_1_CACHE",  true)
DEFINE_CHONK_NOVA_FLAG(chonk_nova_flag_iq3_small_k, "CHONK_NOVA_IQ3_SMALL_K", true)
DEFINE_CHONK_NOVA_FLAG(chonk_nova_flag_moe_compact, "CHONK_NOVA_MOE_COMPACT", true)

static inline bool chonk_nova_stats_enabled() {
    static const bool cached = chonk_nova_env_int_uncached("CHONK_NOVA_STATS", 0) != 0;
    return cached;
}

#undef DEFINE_CHONK_NOVA_FLAG
