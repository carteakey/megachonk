#pragma once

// Pure-C++ checks of the in-graph MoE cache ops: the log of a lookup and the host range of a copy.
// Kept CUDA-header-free so both internal-ops.cu and CPU-only unit tests compile the exact same logic.
// They are defensive: neither case is known to happen with the state that llama-moe-cache.cpp sets up.

#include "ggml.h"
#include "../../ggml-impl.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GGML_MOE_CACHE_FN static inline __host__ __device__
#else
#define GGML_MOE_CACHE_FN static inline
#endif

// the log of ggml_internal_cache_assign: hits, misses, tokens, then (expert, slot) of each hit and of each miss
// a miss that found no slot to replace is logged with slot -1. log[1] counts it, so without an entry the book op would replay
// the slot that an earlier lookup left there
GGML_MOE_CACHE_FN void ggml_moe_cache_log_set(int32_t * log, int32_t k, int32_t expert, int32_t slot) {
    log[3 + 2*k + 0] = expert;
    log[3 + 2*k + 1] = slot;
}

// the slot of entry k, or -1 if the book op has nothing to move for it
GGML_MOE_CACHE_FN int32_t ggml_moe_cache_log_slot(const int32_t * log, int32_t k) {
    const int32_t s = log[3 + 2*k + 1];
    return s < 0 ? -1 : s;
}

// the lru tensor can have one more element after the log: the misses without a slot since the host wrote the tensor
// n_fixed: the elements before the (expert, slot) pairs. returns the index of the counter, or -1 if the tensor has none
static inline int64_t ggml_moe_cache_no_slot_index(int64_t n_elements, int64_t n_fixed) {
    return n_elements > n_fixed && (n_elements - n_fixed) % 2 == 1 ? n_elements - 1 : -1;
}

// the number of experts that a ggml_internal_cache_fill can copy, from the CRF table [n_expert, n_layer] of its lookup
// fills are chained, one per weight. returns 0 if the slots do not come from a lookup in the graph
static inline int64_t ggml_moe_cache_fill_n_expert(const ggml_tensor * fill) {
    for (const ggml_tensor * t = fill->src[0]; t != nullptr; t = t->src[0]) {
        const char * id = ggml_internal_op_id(t);
        if (id != nullptr && strcmp(id, "ggml_internal_cache_assign") == 0) {
            return t->src[3] != nullptr ? t->src[3]->ne[0] : 0;
        }
        const bool is_fill = id != nullptr && strcmp(id, "ggml_internal_cache_fill") == 0;
        const bool is_view = t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
        if (!is_fill && !is_view) {
            return 0;
        }
    }
    return 0;
}

// the first and the last byte of [host, host + size) are mapped: this finds a range that ends early, not a hole in the middle
// size 0: the size is not known, only the first byte is checked
template <typename MappedFn>
static inline bool ggml_moe_cache_host_range_mapped(const char * host, size_t size, MappedFn && mapped) {
    return mapped(host) && (size <= 1 || mapped(host + (size - 1)));
}
