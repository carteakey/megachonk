#pragma once

#include "../llama-arch.h"
#include "../llama-hparams.h"

#include <cstdlib>
#include <cstring>

namespace chonk {

inline bool allow_unverified_router() {
    const char * value = std::getenv("CHONK_FAST_ALLOW_UNVERIFIED_ROUTER");
    return value && std::strcmp(value, "1") == 0;
}

inline const char * fast_router_block_reason(llm_arch arch, uint32_t gating, bool biased, uint32_t groups, bool allow_unverified) {
    if (allow_unverified) {
        return nullptr;
    }
    if (groups > 1) {
        return "n_expert_groups > 1";
    }
    // NemoChonk passed the KLD gate with bias applied to selection scores only.
    if (arch == LLM_ARCH_NEMOCHONK && gating == LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID) {
        return nullptr;
    }
    if (biased) {
        return "exp_probs_b";
    }
    switch (gating) {
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX:        return nullptr;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID:        return "SIGMOID";
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT: return "SOFTMAX_WEIGHT";
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS:  return "SQRT_SOFTPLUS";
        default:                                           return "unknown gating function";
    }
}

} // namespace chonk
