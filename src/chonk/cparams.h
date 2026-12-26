#pragma once

#include "../llama-cparams.h"
#include "ggml-chonk-route-swap.h"
#include "ggml-chonk-psr.h"
#include "ggml-chonk-coprune.h"

#include <cstdint>
#include <vector>

namespace chonk {

// The context parameters of upstream, and the state that the chonk graphs need with them.
struct cparams : llama_cparams {
    bool swa_full      = false; // the window caches keep all positions, as in llama_context_params
    bool chonk_tree    = false; // one explicit DFS verification call only
    bool route_swap_on = false; // this decode call can substitute resident experts, see llama_context::decode
    chonk_swap::config route_swap;
    bool psr_on        = false; // Wave A4a PSR (--chonk-fast / CHONK_FAST_PSR=1), default OFF
    bool psr_calib     = false; // CHONK_FAST_PSR_CALIB=1 explicit ubatch calibration clamp
    chonk::PsrConfig     psr_cfg;
    bool coprune_on       = false; // Wave D2 LuckySpec CoPrune-Cost (CHONK_COPRUNE=1), default OFF
    bool coprune_psr_coop = false; // CHONK_COPRUNE_PSR_COOP=1: run CoPrune first, then PSR on resulting selection (default OFF)
    chonk::CoPruneConfig coprune_cfg;
    std::vector<int32_t> dfly_layers; // Target sparse layers captured for paired DFly2.1 draft (empty = OFF)
};

}
