#include "chonk-shortcut-overlap.cuh"
#include "chonk-nova-flags.cuh"
#include "graph.cuh"

#include <algorithm>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

bool ggml_cuda_shortcut_overlap_enabled() {
    chonk_turbo_apply();
    static const bool cached = [] {
        const char * env = std::getenv("CHONK_SHORTCUT_OVERLAP");
        if (env != nullptr && env[0] != '\0') {
            return env[0] == '1' && env[1] == '\0';
        }
        return chonk_turbo_enabled();
    }();
    return cached;
}

static bool chonk_is_noop(const ggml_tensor * node) {
    return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
           node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
}

static bool chonk_name_starts(const ggml_tensor * t, const char * prefix) {
    return t != nullptr && t->name[0] != '\0' && std::strncmp(t->name, prefix, std::strlen(prefix)) == 0;
}

static const ggml_tensor * chonk_root(const ggml_tensor * t) {
    return t && t->view_src ? t->view_src : t;
}

static void chonk_collect_ancestors(
        const ggml_tensor * node,
        const std::unordered_map<const ggml_tensor *, int> & node_indices,
        std::unordered_set<const ggml_tensor *> & out) {
    if (node == nullptr || out.count(node)) {
        return;
    }
    if (node_indices.find(node) == node_indices.end() && node_indices.find(chonk_root(node)) == node_indices.end()) {
        return;
    }
    out.insert(node);
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (node->src[s]) {
            chonk_collect_ancestors(node->src[s], node_indices, out);
        }
    }
    if (node->view_src) {
        chonk_collect_ancestors(node->view_src, node_indices, out);
    }
}

void ggml_cuda_setup_shortcut_overlap(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    if (!ggml_cuda_shortcut_overlap_enabled() || cuda_ctx == nullptr || cgraph == nullptr) {
        return;
    }

    std::unordered_map<const ggml_tensor *, int> node_indices;
    node_indices.reserve((size_t) cgraph->n_nodes);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        node_indices[cgraph->nodes[i]] = i;
    }

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();

    for (int join_idx = 0; join_idx < cgraph->n_nodes; ++join_idx) {
        ggml_tensor * join = cgraph->nodes[join_idx];
        if (join->op != GGML_OP_ADD || !chonk_name_starts(join, "chonk_sc_join")) {
            continue;
        }

        const ggml_tensor * shared = nullptr;
        const ggml_tensor * routed = nullptr;
        if (chonk_name_starts(join->src[0], "chonk_sc_shared")) {
            shared = join->src[0];
            routed = join->src[1];
        } else if (chonk_name_starts(join->src[1], "chonk_sc_shared")) {
            shared = join->src[1];
            routed = join->src[0];
        } else {
            continue;
        }
        if (shared == nullptr || routed == nullptr) {
            continue;
        }

        // Decode / verify / continuous-batch decode: T<=8, and -np 8/-np 32 one-token rows.
        const int64_t n_tok = std::max(join->ne[1], (int64_t) 1) * std::max(join->ne[2], (int64_t) 1) *
                              std::max(join->ne[3], (int64_t) 1);
        if (n_tok > 32) {
            continue;
        }

        std::unordered_set<const ggml_tensor *> anc_shared;
        std::unordered_set<const ggml_tensor *> anc_routed;
        chonk_collect_ancestors(shared, node_indices, anc_shared);
        chonk_collect_ancestors(routed, node_indices, anc_routed);

        int fork_idx = -1;
        const ggml_tensor * fork_node = nullptr;
        for (int i = 0; i < join_idx; ++i) {
            const ggml_tensor * n = cgraph->nodes[i];
            if (anc_shared.count(n) && anc_routed.count(n)) {
                fork_idx  = i;
                fork_node = n;
            }
        }
        if (fork_idx < 0 || fork_node == nullptr) {
            continue;
        }
        if (stream_ctx.concurrent_events.find(fork_node) != stream_ctx.concurrent_events.end()) {
            continue;
        }

        std::vector<const ggml_tensor *> mixer_branch;
        std::vector<const ggml_tensor *> routed_branch;
        bool unassigned = false;
        for (int i = fork_idx + 1; i < join_idx; ++i) {
            const ggml_tensor * n = cgraph->nodes[i];
            const bool in_shared = anc_shared.count(n) != 0;
            const bool in_routed = anc_routed.count(n) != 0;
            if (in_shared && in_routed) {
                unassigned = true;
                break;
            }
            if (in_shared) {
                mixer_branch.push_back(n);
            } else if (in_routed) {
                routed_branch.push_back(n);
            } else if (chonk_is_noop(n)) {
                mixer_branch.push_back(n);
            } else {
                unassigned = true;
                break;
            }
        }
        if (unassigned || mixer_branch.empty() || routed_branch.empty()) {
            continue;
        }

        ggml_cuda_concurrent_event concurrent_event(2);
        concurrent_event.join_node = join;
        for (const ggml_tensor * n : mixer_branch) {
            concurrent_event.stream_mapping[n] = 1; // aux_stream
        }
        for (const ggml_tensor * n : routed_branch) {
            concurrent_event.stream_mapping[n] = 2;
        }

        concurrent_event.original_order.reserve(mixer_branch.size() + routed_branch.size());
        for (int i = fork_idx + 1; i < join_idx; ++i) {
            concurrent_event.original_order.push_back(cgraph->nodes[i]);
        }

        if (!concurrent_event.is_valid()) {
            continue;
        }

        stream_ctx.concurrent_events.emplace(fork_node, std::move(concurrent_event));

        // Interleave branches so the allocator cannot recycle live tensors.
        int current_node_idx = fork_idx + 1;
        int current_branch   = 0;
        std::vector<const ggml_tensor *> branches[2] = { mixer_branch, routed_branch };
        size_t cursor[2] = { 0, 0 };
        while (current_node_idx < join_idx) {
            if (cursor[0] >= branches[0].size() && cursor[1] >= branches[1].size()) {
                break;
            }
            if (cursor[current_branch] >= branches[current_branch].size()) {
                current_branch ^= 1;
                continue;
            }
            cgraph->nodes[current_node_idx++] = const_cast<ggml_tensor *>(branches[current_branch][cursor[current_branch]++]);
            while (cursor[current_branch] < branches[current_branch].size() &&
                   chonk_is_noop(branches[current_branch][cursor[current_branch]])) {
                cgraph->nodes[current_node_idx++] = const_cast<ggml_tensor *>(branches[current_branch][cursor[current_branch]++]);
            }
            current_branch ^= 1;
        }
    }
}
