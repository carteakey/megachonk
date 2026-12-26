#pragma once

// CHONK_TURBO=1 / --chonk-turbo: turns on the proven 0-ULP NemoChonk flags. A flag that the user has set keeps its value.
// llama and ggml-cuda both apply the profile, so that either one sees the flags before it reads them. Plain C++.

#include <cstdlib> // on Windows also _putenv_s
#include <cstring>

static inline bool chonk_turbo_enabled() {
    const char * val = std::getenv("CHONK_TURBO");
    return val != nullptr && std::strcmp(val, "1") == 0;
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

static inline void chonk_turbo_apply() {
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
}
