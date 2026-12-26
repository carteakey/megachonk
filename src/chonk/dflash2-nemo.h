#pragma once

// NemoChonk-95B DFlash-2 (W=8 / full-block) geometry, prefix-head slicing, and contract helpers.
// Header-only and backend-agnostic so both runtime (dflash2.cpp, speculative.cpp) and CPU tests share it.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace chonk_dflash2 {

inline int32_t parse_selector_prefix_cap(const char * env) {
    if (env == nullptr || *env == '\0') {
        return 0;
    }
    char * end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || v <= 0 || v > 1024) {
        return 0;
    }
    return (int32_t) v;
}

inline int32_t selector_prefix_cap_from_env() {
    static const int32_t cap = parse_selector_prefix_cap(std::getenv("CHONK_DFLASH2_SELECTOR_PREFIX"));
    return cap;
}

struct block_plan {
    int32_t n_block_tokens  = 0; // total tokens in the draft forward block (anchor + masks)
    int32_t n_verify_tokens = 0; // draft tokens to walk from the selector lattice (verify width W = n_verify + 1)
    int32_t n_head_rows     = 0; // lm_head + selector rows computed (0 if full block including anchor)
    int32_t tail_pad_rows   = 0; // zero rows appended to keep t_h_nextn shape [n_embd, n_block_tokens]
    bool    fits            = false;
};

// Compute the draft block geometry and optional lm_head/selector prefix slice for a DFlash-2 decode step.
// Preserves full bidirectional block attention (n_block_tokens == block_size) when full_block is true,
// while capping returned draft tokens to min(params_n_max, dp_n_max, selector_prefix_cap, block_size - 1)
// and enforcing pos0 + n_block_tokens <= n_ctx for both full-block and truncated modes.
inline block_plan resolve_block_plan(
        bool    full_block,
        int32_t params_n_max,
        int32_t dp_n_max,
        int32_t block_size,
        int64_t pos0,
        int64_t n_ctx,
        int32_t selector_prefix_cap = 0,
        bool    skip_anchor_head    = false) {
    block_plan p;
    if (block_size <= 1 || params_n_max <= 0 || pos0 < 0 || n_ctx <= 0) {
        return p;
    }

    int32_t n_max_eff = std::min(params_n_max, block_size - 1);
    if (dp_n_max > 0) {
        n_max_eff = std::min(n_max_eff, dp_n_max);
    }
    if (selector_prefix_cap > 0) {
        n_max_eff = std::min(n_max_eff, selector_prefix_cap);
    }
    if (n_max_eff <= 0) {
        return p;
    }

    p.n_verify_tokens = n_max_eff;
    p.n_block_tokens  = full_block ? block_size : (n_max_eff + 1);
    p.fits            = (pos0 + (int64_t) p.n_block_tokens) <= n_ctx;

    if (selector_prefix_cap > 0) {
        const int32_t active_gen = std::min(selector_prefix_cap, p.n_block_tokens - 1);
        p.n_head_rows   = active_gen;
        p.tail_pad_rows = p.n_block_tokens - (1 + active_gen);
    } else if (skip_anchor_head) {
        p.n_head_rows   = p.n_block_tokens - 1;
        p.tail_pad_rows = 0;
    } else {
        p.n_head_rows   = p.n_block_tokens;
        p.tail_pad_rows = 0;
    }
    return p;
}

// Compute the exact number of lm_head/selector rows for graph_dflash2 when n_seqs_unq == 1 and !d2t.
// Returns n_tokens if slicing is disabled; otherwise returns rows in [1, n_tokens - 1] (anchor skipped).
inline int64_t selector_active_gen_rows(
        int64_t n_tokens,
        int64_t block_size,
        int32_t n_outputs,
        int32_t n_seqs_unq,
        bool    has_d2t,
        bool    skip_anchor_env,
        int32_t selector_prefix_cap) {
    if (n_outputs != 0 || n_seqs_unq != 1 || n_tokens <= 1 || n_tokens > block_size || has_d2t) {
        return 0; // disabled: run full n_tokens rows including anchor
    }
    if (selector_prefix_cap > 0) {
        return std::min<int64_t>(selector_prefix_cap, n_tokens - 1);
    }
    if (skip_anchor_env) {
        return n_tokens - 1;
    }
    return 0;
}

struct nemo_dflash2_contract {
    int32_t n_layer_tgt         = 40;
    int32_t n_embd              = 3072;
    int32_t n_vocab             = 262144;
    int32_t n_layer_dft         = 5;
    int32_t block_size          = 16;
    int32_t conv_kernel_size    = 4;
    int32_t conv_group_size     = 16;
    int32_t selector_rank       = 256;
    int32_t selector_top_k      = 32;
    int32_t mask_token_id       = 999;
    int32_t sliding_window      = 4096;
    bool    causal_attn         = false;
    std::array<int32_t, 5> target_layers = { 1, 11, 20, 30, 40 };
    std::array<bool, 5>    swa_pattern   = { true, true, true, true, false };
    std::array<bool, 5>    rope_pattern  = { true, true, true, true, false };
};

inline bool validate_nemo_dflash2_contract(
        const nemo_dflash2_contract & c,
        int32_t n_verify_tokens,
        int32_t n_rs_seq) {
    if (c.n_layer_tgt <= 0 || c.n_embd <= 0 || c.n_vocab <= 0 || c.n_layer_dft != 5) {
        return false;
    }
    if (c.block_size <= 1 || c.conv_kernel_size <= 0 || c.conv_group_size <= 0) {
        return false;
    }
    if ((c.n_embd % c.conv_group_size) != 0) {
        return false;
    }
    if (c.selector_rank <= 0 || c.selector_top_k <= 0 || c.selector_top_k > 64) {
        return false;
    }
    // Selector lattice packs top_k candidate ids + top_k*top_k pairwise scores into one n_embd row.
    const int64_t row_used = (int64_t) c.selector_top_k + (int64_t) c.selector_top_k * (int64_t) c.selector_top_k;
    if (c.n_embd < row_used) {
        return false;
    }
    if (c.mask_token_id < 0 || c.mask_token_id >= c.n_vocab) {
        return false;
    }
    // Extract layer ids must be strictly ascending (required for zero-copy device feature buffer)
    // and bounded in [0, n_layer_tgt], with final tap at n_layer_tgt (post-last-block readout).
    for (size_t i = 0; i < c.target_layers.size(); ++i) {
        if (c.target_layers[i] < 0 || c.target_layers[i] > c.n_layer_tgt) {
            return false;
        }
        if (i > 0 && c.target_layers[i] <= c.target_layers[i - 1]) {
            return false;
        }
    }
    if (c.target_layers.back() != c.n_layer_tgt) {
        return false;
    }
    // Recurrent partial rollback must cover the verified draft count (W = n_verify_tokens + 1).
    if (n_verify_tokens < 1 || n_verify_tokens >= c.block_size || n_rs_seq < n_verify_tokens) {
        return false;
    }
    return true;
}

} // namespace chonk_dflash2
