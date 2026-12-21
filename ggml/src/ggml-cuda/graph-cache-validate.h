#pragma once

// Pure-C++ validation helpers for CUDA multi-shape graph caching and legacy pool deferral.
// Kept CUDA-header-free so both ggml-cuda.cu and CPU-only unit tests compile the exact same logic.

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

enum ggml_cuda_graph_watch_kind : uint8_t {
    GGML_CUDA_GRAPH_WATCH_SCRATCH   = 0,
    GGML_CUDA_GRAPH_WATCH_NODE_DST  = 1,
    GGML_CUDA_GRAPH_WATCH_NODE_SRC  = 2,
    GGML_CUDA_GRAPH_WATCH_OP_PARAMS = 3,
};

struct ggml_cuda_graph_watch_entry {
    int          idx;
    uint8_t      kind;
    uint8_t      src_idx;
    uint8_t      op;
    const void * data;
    const void * buf;
    uint64_t     params_hash;
};

static inline uint64_t ggml_cuda_graph_hash_op_params(const int32_t * op_params) {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t * p = reinterpret_cast<const uint8_t *>(op_params);
    for (size_t i = 0; i < GGML_MAX_OP_PARAMS; ++i) {
        h ^= (uint64_t) p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline bool ggml_cuda_graph_node_is_compute_boundary(const ggml_tensor * node) {
    if (node == nullptr) {
        return false;
    }
    if (node->ne[0] == 0 || node->ne[1] == 0 || node->ne[2] == 0 || node->ne[3] == 0) {
        return false;
    }
    return node->op != GGML_OP_NONE && node->op != GGML_OP_RESHAPE && node->op != GGML_OP_TRANSPOSE &&
           node->op != GGML_OP_VIEW && node->op != GGML_OP_PERMUTE;
}

template <typename ScratchFn>
static inline void ggml_cuda_graph_watches_collect(
        const ggml_cgraph * cgraph,
        std::vector<ggml_cuda_graph_watch_entry> & watches,
        ScratchFn && get_convert_scratch) {
    watches.clear();
    if (cgraph == nullptr || cgraph->n_nodes <= 0) {
        return;
    }

    int first_compute = -1;
    int last_compute  = -1;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (ggml_cuda_graph_node_is_compute_boundary(cgraph->nodes[i])) {
            if (first_compute < 0) {
                first_compute = i;
            }
            last_compute = i;
        }
    }

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node == nullptr) {
            continue;
        }

        const ggml_tensor * scratch = get_convert_scratch(node);
        if (node->op == GGML_OP_MUL || scratch != nullptr) {
            watches.push_back({ i, GGML_CUDA_GRAPH_WATCH_SCRATCH, 0, (uint8_t) node->op,
                                scratch ? scratch->data : nullptr, nullptr, 0 });
        }

        const bool watch_io = node->op == GGML_OP_MUL_MAT_ID || node->op == GGML_OP_CUSTOM;
        if (watch_io || i == first_compute || i == last_compute) {
            watches.push_back({ i, GGML_CUDA_GRAPH_WATCH_NODE_DST, 0, (uint8_t) node->op,
                                node->data, node->buffer, 0 });
        }

        if (watch_io) {
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                const ggml_tensor * s = node->src[j];
                if (s != nullptr) {
                    watches.push_back({ i, GGML_CUDA_GRAPH_WATCH_NODE_SRC, (uint8_t) j, (uint8_t) node->op,
                                        s->data, s->buffer, 0 });
                }
            }
        }

        if (node->op == GGML_OP_CUSTOM) {
            watches.push_back({ i, GGML_CUDA_GRAPH_WATCH_OP_PARAMS, 0, (uint8_t) node->op,
                                nullptr, nullptr, ggml_cuda_graph_hash_op_params(node->op_params) });
        }
    }
}

template <typename ScratchFn>
static inline bool ggml_cuda_graph_watches_valid(
        const ggml_cgraph * cgraph,
        const std::vector<ggml_cuda_graph_watch_entry> & watches,
        ScratchFn && get_convert_scratch) {
    if (cgraph == nullptr) {
        return false;
    }
    for (const auto & w : watches) {
        if (w.idx < 0 || w.idx >= cgraph->n_nodes) {
            return false;
        }
        const ggml_tensor * node = cgraph->nodes[w.idx];
        if (node == nullptr) {
            return false;
        }
        switch (w.kind) {
            case GGML_CUDA_GRAPH_WATCH_SCRATCH: {
                const ggml_tensor * s = get_convert_scratch(node);
                if ((s ? s->data : nullptr) != w.data) {
                    return false;
                }
                break;
            }
            case GGML_CUDA_GRAPH_WATCH_NODE_DST: {
                if ((uint8_t) node->op != w.op || node->data != w.data || node->buffer != w.buf) {
                    return false;
                }
                break;
            }
            case GGML_CUDA_GRAPH_WATCH_NODE_SRC: {
                if ((uint8_t) node->op != w.op || w.src_idx >= GGML_MAX_SRC) {
                    return false;
                }
                const ggml_tensor * s = node->src[w.src_idx];
                if (s == nullptr || s->data != w.data || s->buffer != w.buf) {
                    return false;
                }
                break;
            }
            case GGML_CUDA_GRAPH_WATCH_OP_PARAMS: {
                if ((uint8_t) node->op != w.op ||
                    ggml_cuda_graph_hash_op_params(node->op_params) != w.params_hash) {
                    return false;
                }
                break;
            }
            default:
                return false;
        }
    }
    return true;
}

// Legacy CUDA pool (VMM: no, e.g. Windows 10 WDDM) capture-safe deferral & sync-before-free logic.
// Templated on backend hooks so both ggml_cuda_pool_leg and CPU unit tests execute identical state transitions.
template <size_t MAX_BUFFERS, typename Hooks>
struct ggml_cuda_legacy_pool_core {
    struct entry {
        void * ptr  = nullptr;
        size_t size = 0;
    };

    entry              buffer_pool[MAX_BUFFERS] = {};
    std::vector<entry> deferred_frees;
    size_t             pool_size = 0;

    void clear_pool(Hooks & hooks) {
        hooks.set_device();
        for (size_t i = 0; i < MAX_BUFFERS; ++i) {
            entry & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                hooks.device_free(b.ptr);
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
        for (const entry & b : deferred_frees) {
            if (b.ptr != nullptr) {
                hooks.device_free(b.ptr);
                pool_size -= b.size;
            }
        }
        deferred_frees.clear();
    }

    void free_ptr(void * ptr, size_t size, Hooks & hooks) {
        for (size_t i = 0; i < MAX_BUFFERS; ++i) {
            entry & b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr  = ptr;
                b.size = size;
                return;
            }
        }
        if (hooks.is_capturing()) {
            // Never call cudaDeviceSynchronize()/cudaFree() or clear cuda_graphs during active capture:
            // defer teardown until capture ends so stack-held graph pointers stay valid.
            deferred_frees.push_back({ ptr, size });
            hooks.mark_pool_invalidated();
            return;
        }
        hooks.log_pool_full();
        hooks.set_device();
        hooks.device_sync();
        hooks.device_free(ptr);
        pool_size -= size;
        hooks.invalidate_graphs();
    }

    void flush_deferred(Hooks & hooks) {
        if (deferred_frees.empty() && !hooks.is_pool_invalidated()) {
            return;
        }
        hooks.set_device();
        hooks.device_sync();
        for (const entry & b : deferred_frees) {
            if (b.ptr != nullptr) {
                hooks.device_free(b.ptr);
                pool_size -= b.size;
            }
        }
        deferred_frees.clear();
        hooks.clear_pool_invalidated();
        hooks.invalidate_graphs();
    }
};
