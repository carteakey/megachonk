#pragma once

#include "../llama-sampler.h"

#include <vector>

namespace chonk {

// The context of every sampler chain, see llama_sampler_chain_init.
struct sampler_chain : llama_sampler_chain {
    bool target_head_only = false;
    bool draft_token_only = false; // private single-greedy MTP chain
};

}

// Only graph-local input addresses move with a saved decode graph. Sampling
// state (history, RNG and transactions) stays with the live chain.
struct llama_sampler_graph_input {
    ggml_tensor ** field;
    ggml_tensor * tensor;
};

bool llama_sampler_save_graph_inputs(llama_sampler * sampler, std::vector<llama_sampler_graph_input> & inputs);

ggml_tensor * llama_sampler_batch_top1(llama_sampler * sampler, ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * logits);
