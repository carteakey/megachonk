#pragma once

// With the MoE cache, the shared expert is computed between the cached experts and the missing ones, so that the
// device has work while the missing experts are copied. The models build the shared expert after build_moe_ffn, as
// upstream does. The hoist moves its nodes to that place in the graph, and no model file has to know about it.

#include <cstdint>
#include <functional>

struct ggml_cgraph;
struct ggml_tensor;
struct llm_graph_context;

namespace chonk {

// Move the nodes [first, n_nodes) of the graph to position pos. Returns false, and changes nothing, if one of them
// reads a node of [pos, first).
bool graph_hoist(ggml_cgraph * gf, int32_t pos, int32_t first);

class shexp_hoist {
public:
    // At the start of build_moe_ffn: the callback to run between the two passes, or an empty one if the shared
    // expert of this layer stays where the model builds it.
    std::function<void()> arm(const llm_graph_context & g, int32_t il);

    // Each named tensor of the model, see llm_graph_context::cb.
    void on_tensor(const llm_graph_context & g, ggml_tensor * cur, const char * name, int32_t il);

private:
    int32_t       layer   = -1;      // layer of the last build_moe_ffn
    int32_t       pos     = -1;      // position between its two passes, -1 if they were not split
    ggml_tensor * early   = nullptr; // shared expert that the model built before build_moe_ffn
    int32_t       early_layer = -1;
};

}
