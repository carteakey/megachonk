#pragma once

#include "ggml.h"

// Only the final projection has a launch where the dispatcher can join a pending fill.
template<class Reads>
static inline bool ggml_cuda_mxfp4_pair_ready(ggml_tensor * const * nodes, int last, Reads reads) {
    for (int j = 0; j <= last; ++j) {
        if (reads(nodes[j], j == last)) return false;
    }
    return true;
}

// A late join can defer a fill read only. Check all other hazards even when that read is pending.
template<class Async, class Overlap>
static inline bool ggml_cuda_async_blocks(const Async & as, const ggml_tensor * node, bool defer_fill,
                                          bool reads_fill, bool reads_call, bool is_fill, Overlap cache_overlap) {
    if (reads_call || (reads_fill && !(defer_fill && node->op == GGML_OP_MUL_MAT_ID))) {
        return true;
    }
    for (const ggml_tensor * book : as.books) {
        const ggml_tensor * states[] = { book, book->src[2], book->src[3], book->src[4] };
        for (const ggml_tensor * state : states) {
            if (cache_overlap(node, state)) {
                return true;
            }
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (node->src[j] != nullptr && cache_overlap(node->src[j], state)) {
                    return true;
                }
            }
        }
    }
    if (!is_fill) {
        for (const auto & f : as.fills) {
            if (cache_overlap(node, f.op) || cache_overlap(node, f.rows)) {
                return true;
            }
        }
    }
    for (const ggml_tensor * call : as.calls) {
        for (int j = 0; j < GGML_MAX_SRC && call->src[j] != nullptr; ++j) {
            if (cache_overlap(node, call->src[j])) {
                return true;
            }
        }
    }
    return false;
}
