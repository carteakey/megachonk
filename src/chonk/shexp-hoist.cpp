#include "shexp-hoist.h"

#include "../llama-graph.h"
#include "../llama-model.h"
#include "../llama-moe-cache.h"

#include <algorithm>
#include <cstring>
#include <unordered_set>

namespace chonk {

bool graph_hoist(ggml_cgraph * gf, int32_t pos, int32_t first) {
    const int32_t n = ggml_graph_n_nodes(gf);
    GGML_ASSERT(pos >= 0 && pos <= first && first <= n);
    ggml_tensor ** nodes = ggml_graph_nodes(gf);

    const std::unordered_set<const ggml_tensor *> passed(nodes + pos, nodes + first);
    for (int32_t i = first; i < n; ++i) {
        if (passed.count(nodes[i]->view_src)) {
            return false;
        }
        for (const ggml_tensor * src : nodes[i]->src) {
            if (passed.count(src)) {
                return false;
            }
        }
    }
    std::rotate(nodes + pos, nodes + first, nodes + n);
    return true;
}

// The architectures whose shared expert is hoisted. The others keep the order of upstream.
static bool hoists(llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK2OCR:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_GLM4_MOE:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_GLM_LOOP:
        case LLM_ARCH_HY_V4_FLASH:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_MISTRAL_LARGE4:
        case LLM_ARCH_NEMOTRON_H_MOE:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_QWEN3NEXT:
            return true;
        default:
            return false;
    }
}

// The output of the shared expert, or of one of its last steps. A gated one is named twice.
static bool is_shexp(const char * name) {
    if (std::strncmp(name, "mtp_", 4) == 0) {
        name += 4;
    }
    for (const char * s : { "ffn_shexp", "ffn_shexp_out", "ffn_shexp_gated", "ffn_moe_shexp" }) {
        if (std::strcmp(name, s) == 0) {
            return true;
        }
    }
    return false;
}

std::function<void()> shexp_hoist::arm(const llm_graph_context & g, int32_t il) {
    layer = il;
    pos   = -1;
    ggml_tensor * built = early_layer == il ? early : nullptr;
    early       = nullptr;
    early_layer = -1;

    if (g.moe_cache == nullptr || !hoists(g.model.arch) || il < 0 || size_t(il) >= g.model.layers.size()) {
        return {};
    }
    const llama_layer & l = g.model.layers[il];
    if (l.ffn_up_shexp == nullptr || l.ffn_down_shexp == nullptr || !g.moe_cache->can_prefetch(g, il)) {
        return {};
    }
    return [this, &g, built]() {
        if (built != nullptr) {
            ggml_build_forward_expand(g.gf, built);
        } else {
            pos = ggml_graph_n_nodes(g.gf);
        }
    };
}

void shexp_hoist::on_tensor(const llm_graph_context & g, ggml_tensor * cur, const char * name, int32_t il) {
    if (g.moe_cache == nullptr || il < 0 || !is_shexp(name)) {
        return;
    }
    if (il != layer) {
        early       = cur;
        early_layer = il;
        return;
    }
    if (pos < 0) {
        return;
    }
    const int32_t first = ggml_graph_n_nodes(g.gf);
    ggml_build_forward_expand(g.gf, cur);
    const int32_t added = ggml_graph_n_nodes(g.gf) - first;
    if (graph_hoist(g.gf, pos, first)) {
        pos += added; // the gate of the shared expert follows it
    } else {
        pos = -1;
    }
}

}
