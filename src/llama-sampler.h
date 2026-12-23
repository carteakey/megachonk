#pragma once

#include "llama.h"

#include <vector>

struct llama_vocab;
struct llama_grammar;

// Only graph-local input addresses move with a saved decode graph. Sampling
// state (history, RNG and transactions) stays with the live chain.
struct llama_sampler_graph_input {
    ggml_tensor ** field;
    ggml_tensor * tensor;
};

bool llama_sampler_save_graph_inputs(llama_sampler * sampler, std::vector<llama_sampler_graph_input> & inputs);

// sampler chain

struct llama_sampler_chain {
    llama_sampler_chain_params params;

    // has .backend_init() been called?
    bool is_init = false;

    uint32_t n_nodes = 0;

    struct info {
        bool is_backend;

        llama_sampler * ptr;
    };

    std::vector<info> samplers;

    // pre-allocated buffer for llama_sampler_sample to avoid repeated allocations
    std::vector<llama_token_data> cur;

    // timing

    mutable int64_t t_sample_us;

    mutable int32_t n_sample;

    bool draft_token_only = false; // private single-greedy MTP chain
};

uint32_t llama_sampler_backend_n_nodes(const llama_sampler * sampler);
void llama_sampler_backend_begin(llama_sampler * sampler);
ggml_tensor * llama_sampler_batch_top1(llama_sampler * sampler, ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * logits);

struct llama_sampler * llama_sampler_init_dry_testing(
        float   dry_multiplier,
        float   dry_base,
        int32_t dry_allowed_length,
        int32_t dry_penalty_last_n,
        const std::vector<std::vector<llama_token>> & seq_breakers);
