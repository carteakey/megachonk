#pragma once

#include "models.h"
#include "llama-moe-cache.h"

#include <functional>

// One shared branch per routed call. Capture the input before any latent projection.
// build_moe_ffn invokes the callback synchronously, and may skip it on fallback.
struct llm_shared_ffn {
    const llm_graph_context & graph;
    const llama_layer & layer;
    ggml_tensor * input;
    llm_ffn_op_type op;
    int il;
    const char * label;
    ggml_tensor * output = nullptr;

    ggml_tensor * get() {
        if (!output) {
            output = graph.build_ffn(input,
                    layer.ffn_up_shexp,   nullptr,
                    layer.ffn_gate_shexp, nullptr,
                    layer.ffn_down_shexp, nullptr,
                    nullptr, op, LLM_FFN_PAR, il);
            graph.cb(output, label, il);
        }
        return output;
    }

    std::function<void()> after_lookup() {
        // Use the same opt-in and per-layer eligibility as the other deferred models.
        if (!layer.ffn_up_shexp || !layer.ffn_down_shexp ||
                !graph.moe_cache || !graph.moe_cache->can_prefetch(graph, il)) {
            return {};
        }
        return [this]() { ggml_build_forward_expand(graph.gf, get()); };
    }
};
